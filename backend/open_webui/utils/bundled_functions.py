"""Install the Functions shipped in open_webui/bundled_functions at startup.

Chewie ships the Artha Router + Gemma pipe and the Chewie Tool Retrieval function it loads by ID. With
ENABLE_BUNDLED_FUNCTIONS=true, each one is created on first boot and its code is replaced whenever the shipped file
changes, so an image deploy is the only step needed. Valves saved by admins are kept; valves left at Default read
their values from the server's environment (CHEWIE_*_URL, CHEWIE_CA_CERT, VLLM_API_KEY).

The source of truth for both files is the artha-router-gemma repository; copy them here unchanged.
"""

import logging
import os
from pathlib import Path

from open_webui.env import ENABLE_FUNCTIONS
from open_webui.models.functions import FunctionForm, FunctionMeta, Functions
from open_webui.models.users import Users
from open_webui.utils.plugin import load_function_module_by_id, replace_imports

log = logging.getLogger(__name__)

BUNDLED_FUNCTIONS_DIR = Path(__file__).resolve().parent.parent / 'bundled_functions'

# (function id, file name, activate). The retrieval function is only loaded by the pipe, so it stays inactive.
BUNDLED_FUNCTIONS = [
    ('chewie_tool_retrieval', 'chewie_tool_retrieval.py', False),
    ('artha_router_gemma', 'artha_router_gemma.py', True),
]

ENABLE_BUNDLED_FUNCTIONS = os.getenv('ENABLE_BUNDLED_FUNCTIONS', 'false').lower() == 'true'


async def _owner_id(existing) -> str | None:
    if existing is not None and existing.user_id:
        return existing.user_id
    admin = await Users.get_super_admin_user()
    return admin.id if admin else None


async def sync_bundled_function(function_id: str, file_name: str, activate: bool) -> str:
    content = replace_imports((BUNDLED_FUNCTIONS_DIR / file_name).read_text(encoding='utf-8'))
    existing = await Functions.get_function_by_id(function_id)

    if existing is not None and existing.content == content:
        status = 'unchanged'
    else:
        module, function_type, frontmatter, _ = await load_function_module_by_id(function_id, content=content)
        meta = FunctionMeta(description=frontmatter.get('description', ''), manifest=frontmatter, toggle=False)
        version = frontmatter.get('version', '')
        form = FunctionForm(
            id=function_id,
            name=frontmatter.get('title', function_id),
            content=content,
            meta=meta,
            commit_message=f'Bundled with Chewie (v{version})' if version else 'Bundled with Chewie',
        )
        user_id = await _owner_id(existing)
        if existing is None:
            await Functions.insert_new_function(user_id, function_type, form, module=module)
            status = 'installed'
        else:
            updated = {**form.model_dump(exclude={'id'}), 'type': function_type}
            await Functions.update_function_by_id(function_id, updated, user_id=user_id, module=module)
            status = 'updated'

    if activate:
        function = await Functions.get_function_by_id(function_id)
        if function is not None and not function.is_active:
            await Functions.update_function_by_id(function_id, {'is_active': True})
            status += ', activated'
    return status


async def sync_bundled_functions() -> None:
    """Never fails startup: a function that cannot be installed is logged and skipped."""
    if not ENABLE_BUNDLED_FUNCTIONS:
        return
    if not ENABLE_FUNCTIONS:
        log.warning('ENABLE_BUNDLED_FUNCTIONS is set but Functions are disabled; skipping bundled functions.')
        return
    for function_id, file_name, activate in BUNDLED_FUNCTIONS:
        try:
            status = await sync_bundled_function(function_id, file_name, activate)
            log.info('Bundled function %s: %s', function_id, status)
        except Exception as e:
            log.exception('Bundled function %s could not be installed: %s', function_id, e)
