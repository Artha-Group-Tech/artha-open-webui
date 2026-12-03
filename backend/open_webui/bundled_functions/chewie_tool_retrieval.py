"""
title: Chewie Tool Retrieval (BM25 + embeddings)
description: Ranks a chat's tools for a request: BM25 keywords plus embeddings from an OpenAI-style /v1/embeddings endpoint (Qwen3-Embedding-0.6B on vLLM), merged with reciprocal rank fusion. Called by the Artha Router + Gemma pipe; on its own it changes nothing in chats.
requirements: rank-bm25==0.2.2
version: 1.2.0
"""
# How it fits together:
#   Open WebUI hands the pipe every tool of the chat (__tools__). The pipe asks this function to rank them for the
#   question and for each part of it, and offers the router only the best few. How many tools to keep is the pipe's
#   job (its TOP_K_* and MAX_TOOLS valves).
#   The ALWAYS_TOOLS valve (default tavily_*) names tools the pipe passes to the router every time, on top of the
#   ranked ones: tools such as web search, whose descriptions may not match the question even when they're needed.
#
# Setup:
#   Admin Panel > Functions > + New Function, paste this file, set the Function ID to chewie_tool_retrieval (the
#   pipe's RETRIEVAL_FUNCTION_ID valve) and save. Then set the valves below: the embedding endpoint, its model and
#   key. It does not need to be enabled as a filter or attached to any model: the pipe loads it by its ID.
#
# Ranking (the same as newpipe/retrieval.py, which came from the openwebui1 backend's utils/tool_retrieval.py):
#   - Each tool is indexed as one text (its name, description and parameter descriptions) plus any example requests
#     from the EXAMPLES valve. A tool scores as its best-matching text.
#   - Dense: cosine similarity between the query, with the Qwen3 query instruction in front, and each text.
#   - Keywords: BM25 over the same texts, words split at camelCase and "_", common words dropped.
#   - The two rankings are merged with reciprocal rank fusion (k = 60).
#   Tool embeddings are cached in memory by a hash of model + text, so each tool is embedded once, and again only
#   when its description changes. If the embedding endpoint fails, the ranking is BM25 alone, and the endpoint is
#   not asked again for COOLDOWN_SECONDS: a broken endpoint costs at most one TIMEOUT per cooldown, not every chat.
#
# Nothing here imports Open WebUI, so it runs the same on the standard Open WebUI and on the openwebui1 fork. All
# libraries it uses (rank-bm25, regex, numpy, openai, certifi) already ship with Open WebUI.

import base64
import fnmatch
import hashlib
import json
import logging
import os
import re
import ssl
import threading
import time
import unicodedata
from collections import defaultdict

import certifi
import numpy as np
import openai
import regex
from openai import OpenAI
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


def error_text(e):
    """"Type: message", plus the cause's: the openai client's "Connection error." keeps why it failed (refused,
    timed out, certificate not trusted) in __cause__."""
    text = f"{type(e).__name__}: {e}"
    if e.__cause__ is not None:
        text += f" ({type(e.__cause__).__name__}: {e.__cause__})"
    return text[:400]


def ssl_context(ca_cert):
    """SSL settings that trust the usual public CAs plus the certificate(s) in ca_cert: PEM text, or the path of a
    .crt file. None when ca_cert is empty: the client's defaults. For endpoints behind Caddy's own certificate
    authority (tls internal), ca_cert is Caddy's root certificate, caddy-root.crt."""
    ca_cert = (ca_cert or "").strip()
    if not ca_cert:
        return None
    if "-----BEGIN" not in ca_cert:
        with open(os.path.expanduser(ca_cert), encoding="utf-8") as f:
            ca_cert = f.read()
    # A one-line valve field can turn the PEM's line breaks into spaces, so read the base64 between the markers.
    blocks = re.findall(r"-----BEGIN CERTIFICATE-----(.*?)-----END CERTIFICATE-----", ca_cert, re.S)
    if not blocks:
        raise ValueError("CA_CERT has no -----BEGIN CERTIFICATE----- block")
    context = ssl.create_default_context(cafile=certifi.where())
    for block in blocks:
        context.load_verify_locations(cadata=base64.b64decode("".join(block.split())))
    return context

RRF_K = 60
MAX_CACHED_VECTORS = 50_000

# Qwen3-Embedding is trained with "Instruct: <task>\nQuery:" in front of queries (not in front of the documents).
QWEN3_QUERY_INSTRUCTION = (
    "Instruct: Given a user's request to an AI assistant, retrieve the tool descriptions "
    "and example requests of the tools needed to carry it out\nQuery:"
)

STOPWORDS = set(
    """a an and are as at be but by can could do does for from get give has have i if in is it
    its me my need of on or our please pull show so that the their them then there these this
    to up us was we what when which who will with would you your""".split()
)

# The tokenizer Open WebUI uses for tool search: words split at camelCase boundaries, CJK runs into character pairs.
WORD_RE = regex.compile(r"[\p{L}\p{N}\p{M}]+")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
CJK_RE = re.compile(r"([぀-ヿ㐀-䶿一-鿿豈-﫿가-힯]+)")


def tokenize(text):
    tokens = []
    for word in WORD_RE.findall(unicodedata.normalize("NFKC", text or "")):
        for part in CAMEL_RE.split(word):
            for chunk in CJK_RE.split(part.casefold()):
                if CJK_RE.fullmatch(chunk):
                    tokens.extend([chunk[i : i + 2] for i in range(len(chunk) - 1)] or [chunk])
                elif chunk:
                    tokens.append(chunk)
    return tokens


def bm25_tokens(text):
    return [token for token in tokenize(text.replace("_", " ")) if token not in STOPWORDS] or ["_"]


def description_text(name, spec):
    properties = (spec.get("parameters") or {}).get("properties") or {}
    params = " ".join(f'{key} {(value or {}).get("description", "")}' for key, value in properties.items())
    return f'{name.replace("_", " ")}: {spec.get("description") or ""} {params}'.strip()


def best_per_tool(docs, scores):
    # Tools ranked by their best-scoring text.
    best = {}
    for (tool, _), score in zip(docs, scores):
        if score > best.get(tool, float("-inf")):
            best[tool] = score
    return sorted(best, key=best.get, reverse=True)


def fuse(*rankings):
    # Reciprocal rank fusion of several tool rankings.
    fused = defaultdict(float)
    for ranking in rankings:
        for rank, tool in enumerate(ranking, start=1):
            fused[tool] += 1 / (RRF_K + rank)
    return sorted(fused, key=fused.get, reverse=True)


def normalized(vectors):
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


def bm25_ranking(query, docs):
    # Tools sharing a word with the query, best BM25 score first. Tools with no word in common are left out: BM25
    # has no evidence for them.
    from rank_bm25 import BM25Okapi

    scores = BM25Okapi([bm25_tokens(text) for _, text in docs]).get_scores(bm25_tokens(query))
    matched = [(doc, score) for doc, score in zip(docs, scores) if score > 0]
    return best_per_tool([doc for doc, _ in matched], [score for _, score in matched])


class EmbeddingUnavailable(RuntimeError):
    """The endpoint failed recently: rank by BM25 alone until the cooldown ends."""


class Filter:
    class Valves(BaseModel):
        EMBEDDING_URL: str = Field(
            default=os.environ.get("CHEWIE_EMBEDDING_URL", "http://localhost:8002/v1"),
            description="OpenAI-style embeddings endpoint (vLLM serving the embedding model). Through Caddy on the "
            "instance: https://<instance IP>:8443/embed/v1 (and set CA_CERT). Through an SSM port forward: "
            "http://localhost:8002/v1, or http://host.docker.internal:8002/v1 from Open WebUI in Docker on a Mac.",
        )
        EMBEDDING_MODEL: str = Field(
            default="Qwen/Qwen3-Embedding-0.6B", description="The model name the endpoint serves"
        )
        API_KEY: str = Field(
            default="",
            description="The endpoint's key (vLLM's VLLM_API_KEY). Empty: the VLLM_API_KEY environment variable of "
            "the Open WebUI server. A key typed here is stored in Open WebUI's database.",
        )
        CA_CERT: str = Field(
            default=os.environ.get("CHEWIE_CA_CERT", ""),
            description="For an https:// endpoint whose certificate is not from a public CA (Caddy's tls internal): "
            "the text of caddy-root.crt, from -----BEGIN CERTIFICATE----- to -----END CERTIFICATE-----, or the "
            "path of that file on the Open WebUI server. Public, not a secret. Empty: public CAs only.",
        )
        USE_EMBEDDINGS: bool = Field(
            default=True, description="Off: rank by BM25 alone, with no embedding endpoint at all"
        )
        QUERY_INSTRUCTION: str = Field(
            default=QWEN3_QUERY_INSTRUCTION,
            description="Put in front of each query before it is embedded (not in front of tool texts). Change it "
            "with the model; empty for models that want no instruction.",
        )
        MAX_TEXT_CHARS: int = Field(
            default=2000,
            description="Texts are cut to this many characters before they are embedded; keep it under the "
            "endpoint's --max-model-len (2048 tokens). BM25 still sees the full text.",
        )
        BATCH_SIZE: int = Field(default=32, description="Texts per embeddings request")
        TIMEOUT_SECONDS: float = Field(
            default=10, description="Give up on one embeddings request after this long (a call takes milliseconds)"
        )
        RETRIES: int = Field(default=1, description="Retries of a failed embeddings request")
        COOLDOWN_SECONDS: float = Field(
            default=30,
            description="After the endpoint fails, rank by BM25 alone for this long before asking it again",
        )
        EXAMPLES: str = Field(
            default="",
            description='Optional JSON with example requests per tool, for tools with thin descriptions: '
            '{"GetLiveQuote": ["what is NVDA trading at"]}. Keys may leave out the "<server id>_" prefix.',
        )
        ALWAYS_TOOLS: str = Field(
            default="tavily_*",
            description="Comma-separated tools passed to the tool-calling model every time, on top of the ranked "
            "ones, whatever the question; wildcards allowed. For tools whose descriptions may not match the "
            "question, such as web search. Default: every Tavily tool. Empty: none.",
        )

    def __init__(self):
        self.valves = self.Valves()
        self._lock = threading.Lock()
        self._vectors = {}  # sha256 of model + text -> normalized embedding
        self._client = None
        self._client_config = None
        self._down_until = 0.0  # time.monotonic() before which the endpoint is not asked again
        self._down_reason = ""
        self._examples_source = None
        self._examples = {}

    # --- what the pipe calls --------------------------------------------------------------------------------

    def rank(self, query, specs):
        """Every tool name in specs ({name: OpenAI function spec}), best first. Blocking: call it in a thread."""
        return self.rank_detailed(query, specs)["ranking"]

    def always(self, names):
        """The tools among names that match ALWAYS_TOOLS, in the valve's order. The pipe adds them to the shortlist
        on top of the ranked tools, so they reach the tool-calling model whatever the question."""
        patterns = [p.strip() for p in (self.valves.ALWAYS_TOOLS or "").split(",") if p.strip()]
        return list(dict.fromkeys(n for p in patterns for n in names if fnmatch.fnmatchcase(n, p)))

    def rank_detailed(self, query, specs):
        """{"ranking": [...], "mode": "hybrid" | "bm25" | "empty", "reason": why not hybrid}. Never raises because
        of the embedding endpoint: if it fails, the ranking is BM25 alone and "reason" says why."""
        docs = self._docs(specs)
        if not docs:
            return {"ranking": [], "mode": "empty", "reason": "no tools"}
        if not self.valves.USE_EMBEDDINGS:
            return {"ranking": self._keywords_only(query, docs, specs), "mode": "bm25", "reason": "USE_EMBEDDINGS is off"}
        try:
            dense = self._dense_ranking(query, docs)
        except Exception as e:
            return {"ranking": self._keywords_only(query, docs, specs), "mode": "bm25",
                    "reason": error_text(e)}
        return {"ranking": fuse(dense, bm25_ranking(query, docs)), "mode": "hybrid", "reason": ""}

    def inlet(self, body: dict) -> dict:
        # Required for Open WebUI to accept this file as a Function. It changes nothing: even if someone enables it
        # as a filter, chats pass through untouched.
        return body

    # --- ranking --------------------------------------------------------------------------------------------

    def _keywords_only(self, query, docs, specs):
        # BM25 alone. When no tool shares a word with the query, every tool, in the order given.
        return bm25_ranking(query, docs) or list(specs)

    def _examples_for(self, name):
        source = self.valves.EXAMPLES or ""
        if source != self._examples_source:
            try:
                parsed = json.loads(source) if source.strip() else {}
                self._examples = {k: [str(x) for x in v] for k, v in parsed.items() if isinstance(v, list)}
            except Exception as e:
                log.warning(f"Tool retrieval: the EXAMPLES valve is not valid JSON, ignored: {e}")
                self._examples = {}
            self._examples_source = source
        if name in self._examples:
            return self._examples[name]
        for key, values in self._examples.items():
            if name.endswith(f"_{key}"):
                return values
        return []

    def _docs(self, specs):
        return [(name, text) for name, spec in specs.items()
                for text in [description_text(name, spec or {}), *self._examples_for(name)]]

    def _dense_ranking(self, query, docs):
        keys = [self._key(text) for _, text in docs]
        # This call's own copy: several rankings run at once (in threads), and one may clear the shared cache.
        with self._lock:
            vectors = {key: self._vectors.get(key) for key in keys}
        missing = [key for key in dict.fromkeys(keys) if vectors[key] is None]
        refused = []
        if missing:
            texts = {key: text for key, (_, text) in zip(keys, docs)}
            new = dict(zip(missing, self._embed_documents([texts[key] for key in missing])))
            vectors.update(new)
            refused = [key for key, vector in new.items() if vector is None]
            with self._lock:
                if len(self._vectors) + len(new) > MAX_CACHED_VECTORS:
                    self._vectors.clear()  # tool sets change rarely; this only guards against unbounded growth
                self._vectors.update({key: vector for key, vector in new.items() if vector is not None})

        query_vector = self._embed([f"{self.valves.QUERY_INSTRUCTION}{query}"])[0]
        for key in refused:  # no dense score for a text the endpoint will not take; cached, so it is not retried
            vectors[key] = np.zeros_like(query_vector)
            with self._lock:
                self._vectors[key] = vectors[key]
        dense_scores = np.stack([vectors[key] for key in keys]) @ query_vector
        return best_per_tool(docs, dense_scores)

    # --- embeddings -----------------------------------------------------------------------------------------

    def _key(self, text):
        return hashlib.sha256(f"{self.valves.EMBEDDING_MODEL}\n{text}".encode()).hexdigest()

    def _get_client(self):
        # One client per setting combination: new valves take effect at once, and are tried right away.
        v = self.valves
        api_key = v.API_KEY or os.environ.get("VLLM_API_KEY") or "none"
        config = (v.EMBEDDING_URL, api_key, v.TIMEOUT_SECONDS, v.RETRIES, v.CA_CERT)
        with self._lock:
            if config != self._client_config:
                context = ssl_context(v.CA_CERT)  # a bad CA_CERT raises: BM25 alone, and the reason says why
                self._client = OpenAI(base_url=v.EMBEDDING_URL, api_key=api_key,
                                      timeout=v.TIMEOUT_SECONDS, max_retries=v.RETRIES,
                                      http_client=openai.DefaultHttpxClient(verify=context) if context else None)
                self._client_config = config
                self._down_until, self._down_reason = 0.0, ""
            return self._client

    def _request(self, texts):
        # One call to the endpoint. While it is marked down, fails at once instead of waiting on it again.
        client = self._get_client()
        wait = self._down_until - time.monotonic()
        if wait > 0:
            raise EmbeddingUnavailable(f"embedding endpoint unavailable ({self._down_reason}); next try in {wait:.0f} s")
        try:
            response = client.embeddings.create(model=self.valves.EMBEDDING_MODEL, input=texts, encoding_format="float")
        except openai.BadRequestError:
            raise  # the endpoint is up; it refused a text (see _embed_documents)
        except Exception as e:  # down, stuck, wrong key or model name: BM25 alone for a while
            self._down_until = time.monotonic() + self.valves.COOLDOWN_SECONDS
            self._down_reason = error_text(e)
            log.warning(f"Tool retrieval: embedding endpoint failed, ranking by BM25 alone for "
                        f"{self.valves.COOLDOWN_SECONDS:.0f} s: {self._down_reason}")
            raise
        if self._down_reason:
            log.info("Tool retrieval: the embedding endpoint answers again; ranking by embeddings + BM25")
            self._down_reason = ""
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    def _embed(self, texts):
        # Normalized vectors for queries. Any failure raises: the ranking then falls back to BM25 alone.
        limit, size = self.valves.MAX_TEXT_CHARS, max(1, self.valves.BATCH_SIZE)
        texts = [text[:limit] for text in texts]
        vectors = []
        for start in range(0, len(texts), size):
            vectors += self._request(texts[start : start + size])
        return normalized(vectors)

    def _embed_documents(self, texts):
        # Normalized vectors for tool texts; None for a text the endpoint refuses even when cut short.
        limit, size = self.valves.MAX_TEXT_CHARS, max(1, self.valves.BATCH_SIZE)
        texts = [text[:limit] for text in texts]
        out = []
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            try:
                out += list(normalized(self._request(batch)))
            except openai.BadRequestError as batch_error:
                # Usually one text is over the endpoint's token limit (a character can be more than one token).
                # Embed this batch one text at a time, so only that text loses its vector, instead of the whole
                # batch failing in every chat.
                single = [self._embed_refused(text) for text in batch]
                if all(vector is None for vector in single):
                    raise batch_error  # it refuses everything: a setup problem (wrong model name?), not one text
                out += single
        return out

    def _embed_refused(self, text):
        error = None
        for attempt in (text, text[: len(text) // 4]):
            try:
                return normalized(self._request([attempt]))[0]
            except openai.BadRequestError as e:
                error = e
        log.warning(f"Tool retrieval: the endpoint refused a tool text even cut short; that tool is ranked by BM25 "
                    f"only: {text[:80]!r}: {error}")
        return None
