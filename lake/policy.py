"""Simple, transparent scope exclusions, tool canonicalization, origin classification, and credential masking."""
import re
import unicodedata
from urllib.parse import unquote

from lake.site_config import canonical_host, site  # noqa: F401  (canonical_host is part of this module's interface)

# Encrypted / opaque provider blobs to drop (NEVER includes visible thinking/reasoning!)
OPAQUE_KEYS = frozenset({
    'signature', 'thinkingsignature', 'thoughtsignature', 'reasoningsignature',
    'encryptedcontent', 'reasoningencryptedcontent', 'encryptedreasoning',
    'encryptedstate', 'redactedcontent', 'ciphertext',
    'providermetadata', 'provideroptions', 'providerstate', 'providerreplay',
    'internalchatmessagemetadatapassthrough', 'replacementhistory',
    'wiretoolinputs', 'serverclassifierrequest', 'serverclassifiercontext',
    'rawresponse', 'rawrequest', 'rawpayload', 'requestbody', 'responsebody',
    'cookie', 'setcookie', 'sessioncookie', 'privatekey', 'clientsecret',
    'accesstoken', 'refreshtoken', 'idtoken', 'bearertoken', 'awssecretaccesskey',
})

_NON_SECRET_VALUE = (
    r"(?:None|null|true|false|int|str|float|bool|dict|list|bytes|any|object|string|number|boolean|"
    r"required|optional|missing|empty|invalid|expired|masked|redacted|"
    r"os\.(?:getenv|environ)|process\.env|env\.|getenv|strtok|split|strip|read|load|get_|"
    r"\[credential masked\]|<redacted>|\$\{|\"\"|''|``)"
)

SECRET_RE = re.compile(
    r"-----BEGIN [ A-Z]*PRIVATE KEY-----[\s\S]*?(?:-----END [ A-Z]*PRIVATE KEY-----|$)|"
    r"\bbearer\s+(?![{\[<$])[a-zA-Z0-9_.+/=-]{12,}|"
    r"://[^/\s:@]+:[^/\s@]+@|"
    r"\b(?:sk-[a-zA-Z0-9_-]{20,}|gh[pousr]_\w{25,}|github_pat_\w{25,}|AKIA[0-9A-Z]{16}|"
    r"xox[abprs]-[\w-]{12,}|ya29\.[\w-]{20,}|AIza[\w-]{35}|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{5,})|"
    r"""(?:"[\w-]{0,64}(?:api[_-]?key|password|passwd|secret[_-]?access[_-]?key|client[_-]?secret|access[_-]?token|refresh[_-]?token|auth[_-]?token|bearer[_-]?token|session[_-]?token)"\s*:\s*"(?!""" + _NON_SECRET_VALUE + r""")[^"\r\n]{6,}")|"""
    r"""(?:\b[\w-]{0,64}(?:api[_-]?key|password|passwd|secret[_-]?access[_-]?key|client[_-]?secret|access[_-]?token|refresh[_-]?token|auth[_-]?token|bearer[_-]?token|session[_-]?token)\b['"]?\s*[:=]\s*(?!""" + _NON_SECRET_VALUE + r"""\b)(?:"[^"\r\n]{6,}"|'[^'\r\n]{6,}'|(?![a-zA-Z_][\w.]*\s*\()[^\s,;'"`()\[\]{}]{8,}))""",
    re.IGNORECASE,
)


def norm_path(p: str | None) -> str:
    if not p:
        return ''
    p = unicodedata.normalize('NFKC', unquote(p)).casefold().replace('\\', '/')
    p = re.sub(r'^/(?:/\?/)?([a-z]:/)', r'\1', p.removeprefix('file://'))
    return p.rstrip('/')


def is_excluded_path(p: str | None) -> bool:
    if not p:
        return False
    parts = norm_path(p).split('/')
    return not site().excluded_folders.isdisjoint(parts)


def project_name_from_cwd(cwd: str | None) -> str | None:
    if not cwd:
        return None
    p = norm_path(cwd)
    if not p or p in ('/', '/root', '/tmp', '/var/tmp'):
        return None
    parts = [x for x in p.split('/') if x]
    if not parts:
        return None
    # Strip leading home/projects prefixes to get the meaningful project folder
    for anchor in site().project_anchors:
        if anchor in parts:
            idx = parts.index(anchor)
            if idx + 1 < len(parts):
                return parts[idx + 1]
    if len(parts) <= 2 and parts[0] in ('users', 'home'):
        return '~home'
    return parts[-1]


def mask_text(text: str | None) -> tuple[str | None, bool]:
    if not text or not isinstance(text, str):
        return text, False
    masked = SECRET_RE.sub('[credential masked]', text)
    return masked, (masked != text)


def strip_opaque(obj, depth: int = 0):
    """Remove encrypted provider blobs/signatures while keeping all readable data."""
    if depth > 40:
        return None
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            simple = k.lower().replace('_', '').replace('-', '')
            if simple in OPAQUE_KEYS:
                continue
            out[k] = strip_opaque(v, depth + 1)
        return out
    if isinstance(obj, list):
        return [strip_opaque(x, depth + 1) for x in obj]
    return obj


def canonical_tool_name(name: str | None) -> str:
    if not name:
        return 'other'
    n = name.lower().strip()
    if n.startswith('mcp__'):
        # Check inner name for common wrapped tools
        tail = n.split('__')[-1]
        if tail in ('shell', 'execute', 'bash', 'run_command'):
            return 'shell'
        return 'mcp'
    if n in ('bash', 'shell', 'exec_command', 'shell_command', 'run_command', 'local_shell_call',
             'commandexecution', 'exec', 'execute', 'terminal', 'run_shell_command'):
        return 'shell'
    if n in ('read', 'read_file', 'view_file', 'view_file_outline', 'view_code_item', 'cat', 'open_file', 'read_resource'):
        return 'read_file'
    if n in ('write', 'write_file', 'write_to_file', 'create_file'):
        return 'write_file'
    if n in ('edit', 'edit_file', 'multi_edit', 'replace_file_content', 'multi_replace_file_content',
             'apply_patch', 'patch', 'filechange', 'notebookedit'):
        return 'edit_file'
    if n in ('grep', 'grep_search', 'glob', 'find_by_name', 'list_dir', 'ls', 'search', 'codebase_search',
             'ripgrep', 'tool_search', 'tool_search_call', 'find_files'):
        return 'search'
    if n in ('websearch', 'web_search', 'web_search_call', 'webfetch', 'web_fetch', 'search_web',
             'read_url_content', 'fetch', 'browser', 'open_page'):
        return 'web'
    if n in ('agent', 'task', 'subagent', 'invoke_subagent', 'spawn_agent', 'send_input', 'wait',
             'wait_agent', 'resume_agent', 'close_agent', 'collabagenttoolcall', 'workflow',
             'collaboration', 'send_message', 'delegate'):
        return 'subagent'
    return 'other'


# Shared automation/relay text pattern heuristics for `role == 'user'`
_AUTOMATION_PREFIXES = (
    '<task-notification>',
    '<system-reminder>',
    '<command-name>',
    '<local-command-stdout>',
    '<local-command-caveat>',
    '<background-result',
    '<scheduled-task',
    '<alarm',
    'This session is being continued from a previous conversation',
    'Continue from where you left off',
    'Continue.',
)

_RELAY_PATTERNS = (
    '<subagent_notification',
    '[Message]',
    '<forwarded-message',
    '<delegation',
)


def classify_user_text(text: str | None) -> tuple[str, str]:
    """Fallback text-based origin classification for role='user' messages when metadata is absent."""
    if not text or not text.strip():
        return 'unknown', 'empty-user-text'
    s = text.lstrip()
    for pfx in _AUTOMATION_PREFIXES:
        if s.startswith(pfx):
            if pfx == 'Continue.':
                if s.strip() == 'Continue.':
                    return 'automation', 'auto-continue'
                continue
            return 'automation', f'text-prefix:{pfx[:24]}'
    for pat in _RELAY_PATTERNS:
        if pat in s[:400]:
            return 'relay', f'text-marker:{pat}'
    # Short exact Ralph/watchdog auto-continue nudges
    low = s.strip().lower()
    if low in ('continue', 'continue.', 'keep going', 'proceed'):
        return 'unknown', 'short-nudge'
    return 'human', 'direct-user'
