-- Unified cross-harness session lake schema.
-- Every harness (Claude Code, Codex, OpenCode, Antigravity, Orchestra, Cursor)
-- normalizes into the exact same tables so downstream learning/benchmark tools
-- never need harness-specific parsing.

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA temp_store = MEMORY;

CREATE TABLE IF NOT EXISTS sources (
    source_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    source_origin   TEXT NOT NULL,          -- 'restic', 'legacy-vault', 'acap', 'live'
    snapshot_id     TEXT,                   -- restic short_id or NULL
    host            TEXT NOT NULL,
    harness         TEXT NOT NULL,
    source_path     TEXT NOT NULL,
    byte_size       INTEGER,
    content_sha256  TEXT,
    ingested_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    sessions_count  INTEGER DEFAULT 0,
    turns_count     INTEGER DEFAULT 0,
    warning_count   INTEGER DEFAULT 0,
    UNIQUE(source_origin, snapshot_id, host, source_path)
);

CREATE TABLE IF NOT EXISTS sessions (
    session_key             TEXT PRIMARY KEY,   -- '<harness>:<host>:<native_id>'
    harness                 TEXT NOT NULL,      -- 'claude','codex','opencode','antigravity','orchestra','cursor'
    host                    TEXT NOT NULL,
    native_id               TEXT NOT NULL,
    agent_id                TEXT,               -- subagent/worker ID if applicable
    agent_role              TEXT,               -- subagent type/role (e.g. 'research','Explore','guardian')
    parent_session_key      TEXT,               -- resolved sessions.session_key
    parent_native_id        TEXT,               -- raw native parent ID
    fork_from_session_key   TEXT,               -- resolved sessions.session_key if forked
    fork_from_native_id     TEXT,
    root_session_key        TEXT,               -- top-level ancestor in session tree
    nesting_depth           INTEGER DEFAULT 0,
    cwd                     TEXT,
    project_name            TEXT,
    title                   TEXT,
    model                   TEXT,
    started_at              TEXT,               -- ISO-8601 UTC
    ended_at                TEXT,               -- ISO-8601 UTC
    started_ms              INTEGER,
    ended_ms                INTEGER,
    duration_ms             INTEGER,
    turn_count              INTEGER DEFAULT 0,
    human_message_count     INTEGER DEFAULT 0,
    relay_message_count     INTEGER DEFAULT 0,
    automation_message_count INTEGER DEFAULT 0,
    tool_call_count         INTEGER DEFAULT 0,
    thinking_block_count    INTEGER DEFAULT 0,
    input_tokens            INTEGER DEFAULT 0,
    output_tokens           INTEGER DEFAULT 0,
    cache_read_tokens       INTEGER DEFAULT 0,
    cache_write_tokens      INTEGER DEFAULT 0,
    reasoning_tokens        INTEGER DEFAULT 0,
    cost_usd                REAL,
    source_origin           TEXT NOT NULL,
    source_ref              TEXT,
    meta_json               TEXT
);

CREATE INDEX IF NOT EXISTS idx_sessions_harness_host ON sessions(harness, host);
CREATE INDEX IF NOT EXISTS idx_sessions_parent ON sessions(parent_session_key);
CREATE INDEX IF NOT EXISTS idx_sessions_root ON sessions(root_session_key);
CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project_name);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_ms);
CREATE INDEX IF NOT EXISTS idx_sessions_native ON sessions(harness, native_id);

CREATE TABLE IF NOT EXISTS session_links (
    parent_session_key  TEXT NOT NULL,
    child_session_key   TEXT NOT NULL,
    relation            TEXT NOT NULL,          -- 'subagent','fork','relay','workflow_worker','spawn'
    source_call_id      TEXT,
    PRIMARY KEY(parent_session_key, child_session_key, relation)
);

CREATE TABLE IF NOT EXISTS turns (
    turn_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_key         TEXT NOT NULL REFERENCES sessions(session_key) ON DELETE CASCADE,
    seq                 INTEGER NOT NULL,
    native_item_id      TEXT,
    parent_item_id      TEXT,
    timestamp           TEXT,                   -- ISO-8601 UTC
    timestamp_ms        INTEGER,
    duration_ms         INTEGER,
    role                TEXT NOT NULL,          -- 'user','assistant','system','developer','tool','compaction','error','metadata'
    origin_kind         TEXT NOT NULL,          -- 'human','relay','automation','agent','tool','unknown'
    origin_detail       TEXT,                   -- specific signal that determined origin_kind
    sender_session_key  TEXT,                   -- sender session if relayed
    model               TEXT,
    stop_reason         TEXT,
    input_tokens        INTEGER,
    output_tokens       INTEGER,
    cache_read_tokens   INTEGER,
    cache_write_tokens  INTEGER,
    reasoning_tokens    INTEGER,
    cost_usd            REAL,
    text_preview        TEXT,
    source_line         INTEGER,
    UNIQUE(session_key, seq)
);

CREATE INDEX IF NOT EXISTS idx_turns_session_seq ON turns(session_key, seq);
CREATE INDEX IF NOT EXISTS idx_turns_origin ON turns(origin_kind);
CREATE INDEX IF NOT EXISTS idx_turns_time ON turns(timestamp_ms);

CREATE TABLE IF NOT EXISTS blocks (
    block_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_key         TEXT NOT NULL REFERENCES sessions(session_key) ON DELETE CASCADE,
    turn_id             INTEGER NOT NULL REFERENCES turns(turn_id) ON DELETE CASCADE,
    ordinal             INTEGER NOT NULL,
    kind                TEXT NOT NULL,          -- 'text','thinking','thinking_summary','thinking_redacted','tool_call','tool_result','error','compaction','media','instruction'
    text                TEXT,
    thinking_kind       TEXT,                   -- 'full','summary','updates','encrypted_only'
    call_id             TEXT,
    tool_name           TEXT,
    media_mime          TEXT,
    media_sha256        TEXT,
    media_bytes         INTEGER,
    credential_masked   INTEGER DEFAULT 0,
    raw_json            TEXT
);

CREATE INDEX IF NOT EXISTS idx_blocks_turn ON blocks(turn_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_blocks_session_kind ON blocks(session_key, kind);
CREATE INDEX IF NOT EXISTS idx_blocks_call ON blocks(session_key, call_id);

CREATE TABLE IF NOT EXISTS tool_invocations (
    invocation_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    session_key         TEXT NOT NULL REFERENCES sessions(session_key) ON DELETE CASCADE,
    call_id             TEXT,
    tool_name           TEXT NOT NULL,
    canonical_tool      TEXT NOT NULL,          -- 'shell','read_file','write_file','edit_file','search','web','subagent','mcp','other'
    request_turn_id     INTEGER REFERENCES turns(turn_id) ON DELETE CASCADE,
    response_turn_id    INTEGER REFERENCES turns(turn_id) ON DELETE SET NULL,
    started_ms          INTEGER,
    completed_ms        INTEGER,
    duration_ms         INTEGER,
    arguments_json      TEXT,
    output_text         TEXT,
    status              TEXT NOT NULL DEFAULT 'unknown', -- 'completed','error','pending','cancelled','unknown'
    is_error            INTEGER DEFAULT 0,
    exit_code           INTEGER,
    error_text          TEXT,
    spawned_session_key TEXT,
    credential_masked   INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_tools_session ON tool_invocations(session_key);
CREATE INDEX IF NOT EXISTS idx_tools_canonical ON tool_invocations(canonical_tool, is_error);
CREATE INDEX IF NOT EXISTS idx_tools_call_id ON tool_invocations(session_key, call_id);
CREATE INDEX IF NOT EXISTS idx_tools_req_turn ON tool_invocations(request_turn_id);
CREATE INDEX IF NOT EXISTS idx_tools_resp_turn ON tool_invocations(response_turn_id);

-- Harness-owned artifacts (memories, Antigravity brain/planner files, Claude plans/memories,
-- Codex memories/goals, OpenCode instructions, Orchestra briefs, workflow summaries).
CREATE TABLE IF NOT EXISTS harness_artifacts (
    artifact_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    harness             TEXT NOT NULL,          -- 'claude','codex','opencode','antigravity','orchestra'
    host                TEXT NOT NULL,
    session_key         TEXT,                   -- linked sessions.session_key if session-scoped (nullable)
    project_name        TEXT,
    cwd                 TEXT,
    artifact_kind       TEXT NOT NULL,          -- 'memory','brain_artifact','plan','goal','instruction','brief','workflow_summary'
    name                TEXT NOT NULL,          -- filename or logical key (e.g. 'MEMORY.md', 'implementation_plan.md')
    relative_path       TEXT,
    content_text        TEXT,
    content_sha256      TEXT NOT NULL,
    byte_size           INTEGER,
    updated_at          TEXT,
    credential_masked   INTEGER DEFAULT 0,
    source_origin       TEXT NOT NULL,
    source_ref          TEXT,
    meta_json           TEXT,
    UNIQUE(harness, host, artifact_kind, name, content_sha256)
);

CREATE INDEX IF NOT EXISTS idx_artifacts_harness_kind ON harness_artifacts(harness, artifact_kind);
CREATE INDEX IF NOT EXISTS idx_artifacts_session ON harness_artifacts(session_key);
CREATE INDEX IF NOT EXISTS idx_artifacts_project ON harness_artifacts(project_name);

CREATE TABLE IF NOT EXISTS parse_issues (
    issue_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    source_origin   TEXT NOT NULL,
    source_ref      TEXT NOT NULL,
    session_key     TEXT,
    line_no         INTEGER,
    kind            TEXT NOT NULL,
    detail          TEXT
);

-- Handy cross-harness views
CREATE VIEW IF NOT EXISTS v_harness_summary AS
SELECT
    harness,
    COUNT(*) AS sessions,
    SUM(CASE WHEN parent_session_key IS NOT NULL THEN 1 ELSE 0 END) AS child_sessions,
    SUM(turn_count) AS turns,
    SUM(human_message_count) AS human_msgs,
    SUM(relay_message_count) AS relay_msgs,
    SUM(automation_message_count) AS auto_msgs,
    SUM(tool_call_count) AS tool_calls,
    SUM(thinking_block_count) AS thinking_blocks,
    SUM(input_tokens) AS input_tokens,
    SUM(output_tokens) AS output_tokens,
    SUM(cache_read_tokens) AS cache_read_tokens,
    SUM(reasoning_tokens) AS reasoning_tokens,
    ROUND(COALESCE(SUM(cost_usd), 0), 2) AS cost_usd
FROM sessions
GROUP BY harness
ORDER BY sessions DESC;

CREATE VIEW IF NOT EXISTS v_thinking_coverage AS
SELECT
    s.harness,
    b.kind,
    b.thinking_kind,
    COUNT(*) AS block_count,
    COUNT(DISTINCT b.session_key) AS session_count,
    SUM(COALESCE(LENGTH(b.text), 0)) AS total_chars
FROM blocks b
JOIN sessions s ON s.session_key = b.session_key
WHERE b.kind IN ('thinking', 'thinking_summary', 'thinking_redacted')
GROUP BY s.harness, b.kind, b.thinking_kind
ORDER BY s.harness, block_count DESC;

CREATE VIEW IF NOT EXISTS v_artifact_summary AS
SELECT
    harness,
    artifact_kind,
    COUNT(*) AS artifact_count,
    SUM(COALESCE(byte_size, 0)) AS total_bytes
FROM harness_artifacts
GROUP BY harness, artifact_kind
ORDER BY harness, artifact_count DESC;
