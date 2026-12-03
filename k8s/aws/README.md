# Artha OpenWebUI AWS Deployment

This deploys OpenWebUI to the existing `artha-ai` namespace and exposes it at
`https://chewie.artha.vc`.

## Runtime

- Namespace: `artha-ai`
- Public host: `chewie.artha.vc`
- Temporary legacy host: `chat.artha.vc`
- Ollama URL: `http://ollama.artha-models.svc.cluster.local:11434`
- PR Knowledge MCP URL: `http://pr-knowledge-mcp.artha-ai.svc.cluster.local:8010/mcp`
- Qdrant URL: `http://qdrant-pr-knowledge.artha-ai.svc.cluster.local:6333`

## Database

Use the existing Aurora PostgreSQL cluster through `DATABASE_URL`; do not use DocumentDB for
OpenWebUI because OpenWebUI expects a relational SQL database.

The recommended production layout is:

```text
Aurora host: artha-prod-aps1-aurora.cluster-c3s00kkeqp20.ap-south-1.rds.amazonaws.com
Database: existing production database chosen for shared app metadata
Schema: open_webui
User: open_webui
```

OpenWebUI will create its own tables inside the `open_webui` schema on first boot/migration.

Create `open-webui-secrets` from `secret.example.yaml` with:

- `WEBUI_SECRET_KEY`
- `OAUTH_CLIENT_SECRET`
- `DATABASE_URL`
- `DATABASE_SCHEMA`
- `LITELLM_MASTER_KEY`

- `ANTHROPIC_API_KEY`

The deployment workflow populates `LITELLM_MASTER_KEY` from the GitHub environment
secret `OPEN_WEBUI_LITELLM_MASTER_KEY`, and `ANTHROPIC_API_KEY` from the secret of the same name.

## Model connections

OpenWebUI has one OpenAI-compatible connection: the LiteLLM `model-gateway`. Its URL, key and
config are set from the deployment on every start (`OPEN_WEBUI_CONFIG_OVERRIDE_KEYS`), so a
connection or key added under Admin → Settings → Connections is wiped at the next restart.
To add a model or provider, add it to the `model-gateway-config` ConfigMap in `deployment.yaml`
and put its key in `open-webui-secrets`; the deploy restarts the gateway to load it.
Anthropic models (`anthropic-claude-*`) use `ANTHROPIC_API_KEY` this way.

The `model-gateway` ServiceAccount is annotated with the Terraform-managed
Bedrock IRSA role from the `model_gateway_ai_irsa_role_arn` output in
`artha-infra`.

The Keycloak redirect URI must be:

```text
https://chewie.artha.vc/oauth/oidc/callback
```

## Artha Router + Gemma (GPU EC2 models)

The model **Artha Router + Gemma** is the pipe Function in
`backend/open_webui/bundled_functions/artha_router_gemma.py`. It loads the Function
`chewie_tool_retrieval` from the same folder by its ID. With `ENABLE_BUNDLED_FUNCTIONS=true`, OpenWebUI
installs both Functions at startup and activates the pipe. When either shipped file changes, startup replaces
the stored code, and the valves an admin saved are kept. Both files come from the `artha-router-gemma`
repository; copy them over unchanged (ruff skips this folder).

Valves left at Default read these from the deployment:

| Env var                                | Value                                                                             |
| -------------------------------------- | --------------------------------------------------------------------------------- |
| `CHEWIE_ROUTER_URL`, `CHEWIE_TASK_URL` | `https://${CHEWIE_GPU_HOST}:8443/qwen/v1`                                         |
| `CHEWIE_GEMMA_URL`                     | `https://${CHEWIE_GPU_HOST}:8443/gemma/v1`                                        |
| `CHEWIE_EMBEDDING_URL`                 | `https://${CHEWIE_GPU_HOST}:8443/embed/v1`                                        |
| `VLLM_API_KEY`                         | GitHub secret `CHEWIE_VLLM_API_KEY`                                               |
| `CHEWIE_CA_CERT`                       | GitHub secret `CHEWIE_CA_CERT`: PEM text of the instance's Caddy root certificate |

`CHEWIE_GPU_HOST` is `chewie-gpu.artha.internal`, in the VPC's private hosted zone. Because this name never
changes, Chewie needs no daily edits. The GPU instance has to keep three things in place:

1. **DNS:** at boot, UPSERT the A record `chewie-gpu.artha.internal` to its private IP, with a TTL of 60. Its
   instance role needs `route53:ChangeResourceRecordSets` on the `artha.internal` zone, limited to that name.
2. **TLS:** Caddy serves `chewie-gpu.artha.internal:8443` with `tls internal`. Its local CA (root certificate and
   key) is restored from Secrets Manager before Caddy starts, so `CHEWIE_CA_CERT` stays valid across instances.
3. **Network:** the instance's security group allows TCP 8443 from the EKS nodes/pods.

Users only see the model once an admin shares it: Workspace → Models → **Artha Router + Gemma** → access.
Turn on its tools (for example Tavily) on the same page.
If the model replies _"the answer could not be written (APIConnectionError)"_, check these on the GPU instance,
in order: the DNS record, the security group, the models.

## Rollback

LibreChat deploy assets are left intact. To roll back, restore the previous LibreChat Helm
release/ingress for the chat host.
