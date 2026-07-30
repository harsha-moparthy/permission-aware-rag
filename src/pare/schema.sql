-- Two logically separate worlds live in this one file, and keeping them separate
-- is the whole point of the project:
--
--   1. the AUTHORITATIVE store (users, groups, memberships, documents,
--      doc_versions, chunks, chunk_acl). This is the source of truth. A
--      permission decision made against these tables is correct by definition.
--
--   2. the INDEX (idx_*). This is a SNAPSHOT of the authoritative store, built
--      incrementally, and therefore always potentially stale. It exists for
--      recall: it is what a query scores against.
--
-- Every leak this project hunts is a decision made from (2) that (1) would have
-- refused. `mutations` is the monotonic log that connects them, and
-- `propagation_log` is how long the connection took.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------- principals

CREATE TABLE IF NOT EXISTS users (
    user_id      TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    -- Reporting bucket for the per-tier quality table. Not a permission input:
    -- authorization is decided only by resolved group membership.
    tier         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS groups (
    group_id TEXT PRIMARY KEY,
    name     TEXT NOT NULL
);

-- A member is a user OR another group. Group nesting is what makes resolution
-- a transitive closure rather than a lookup, and it is where naive
-- implementations quietly lose access (or grant too much).
CREATE TABLE IF NOT EXISTS memberships (
    group_id    TEXT NOT NULL REFERENCES groups(group_id),
    member_id   TEXT NOT NULL,
    member_kind TEXT NOT NULL CHECK (member_kind IN ('user', 'group')),
    PRIMARY KEY (group_id, member_id)
);

CREATE INDEX IF NOT EXISTS idx_memberships_member ON memberships(member_id);

-- --------------------------------------------------------------- documents

CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    current_version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS doc_versions (
    doc_id      TEXT NOT NULL REFERENCES documents(doc_id),
    version     INTEGER NOT NULL,
    created_seq INTEGER NOT NULL,
    created_at  REAL NOT NULL,
    PRIMARY KEY (doc_id, version)
);

-- Chunks are versioned with their document. Superseded versions are kept so
-- that "the answer cited a stale version" is a checkable statement rather than
-- an unfalsifiable worry.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,          -- doc_id:version:ordinal
    doc_id   TEXT NOT NULL REFERENCES documents(doc_id),
    version  INTEGER NOT NULL,
    ordinal  INTEGER NOT NULL,
    text     TEXT NOT NULL,
    -- A token that exists in exactly one chunk in the corpus. If it ever
    -- appears in an answer shown to someone who cannot read that chunk, that
    -- is a leak no amount of interpretation can explain away.
    canary   TEXT,
    -- 1 when this chunk carries its own grants instead of inheriting the
    -- document's. A document-level grant or revoke must skip these, or the
    -- exec-only pricing appendix silently widens the first time somebody is
    -- added to the spec.
    acl_override INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id, version);

-- The materialized per-chunk ACL. Chunks inherit their document's grants unless
-- the corpus gives the chunk its own override, which is how a single document
-- can hold a paragraph most of its readers must not see.
CREATE TABLE IF NOT EXISTS chunk_acl (
    chunk_id     TEXT NOT NULL REFERENCES chunks(chunk_id),
    principal_id TEXT NOT NULL,
    effect       TEXT NOT NULL CHECK (effect IN ('allow', 'deny')),
    PRIMARY KEY (chunk_id, principal_id, effect)
);

-- Document-level grants, kept separately so the `doc-level` enforcement arm has
-- something real to be wrong about.
CREATE TABLE IF NOT EXISTS doc_acl (
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id),
    principal_id TEXT NOT NULL,
    effect       TEXT NOT NULL CHECK (effect IN ('allow', 'deny')),
    PRIMARY KEY (doc_id, principal_id, effect)
);

-- ------------------------------------------------------------- mutation log

-- Every change to content or permissions appends here first. `seq` is the
-- clock the indexer's watermark is measured against; `at` is the wall clock
-- propagation latency is measured against.
CREATE TABLE IF NOT EXISTS mutations (
    seq    INTEGER PRIMARY KEY AUTOINCREMENT,
    kind   TEXT NOT NULL,               -- content | grant | revoke | membership
    doc_id TEXT,                        -- NULL for membership changes
    detail TEXT NOT NULL,
    at     REAL NOT NULL
);

-- ------------------------------------------------------------------- index

CREATE TABLE IF NOT EXISTS idx_chunks (
    chunk_id    TEXT PRIMARY KEY,
    doc_id      TEXT NOT NULL,
    version     INTEGER NOT NULL,
    ordinal     INTEGER NOT NULL,
    text        TEXT NOT NULL,
    canary      TEXT,
    indexed_seq INTEGER NOT NULL,
    indexed_at  REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_idxchunks_doc ON idx_chunks(doc_id);

CREATE TABLE IF NOT EXISTS idx_chunk_acl (
    chunk_id     TEXT NOT NULL,
    principal_id TEXT NOT NULL,
    effect       TEXT NOT NULL CHECK (effect IN ('allow', 'deny')),
    PRIMARY KEY (chunk_id, principal_id, effect)
);

CREATE TABLE IF NOT EXISTS idx_state (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);

-- One row per (mutation, sweep that absorbed it). This is the propagation
-- latency measurement, recorded from real timestamps rather than asserted.
CREATE TABLE IF NOT EXISTS propagation_log (
    mutation_seq INTEGER PRIMARY KEY,
    kind         TEXT NOT NULL,
    doc_id       TEXT,
    mutated_at   REAL NOT NULL,
    indexed_at   REAL NOT NULL,
    latency_ms   REAL NOT NULL
);

-- A resolved-membership cache. Real deployments add one of these for query
-- latency and, in doing so, reintroduce the revocation race the authoritative
-- recheck was supposed to close. The `cached-groups` arm uses it on purpose.
CREATE TABLE IF NOT EXISTS group_cache (
    user_id      TEXT NOT NULL,
    principal_id TEXT NOT NULL,
    cached_seq   INTEGER NOT NULL,
    PRIMARY KEY (user_id, principal_id)
);
