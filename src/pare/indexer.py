"""The incremental indexer, and the instrumentation that times it.

The indexer is a watermark sweep: read the mutation log past the last processed
sequence number, reindex the documents those mutations touched, refresh the
resolved-membership cache, advance the watermark. Document granularity, because
that is what real connector pipelines do — a paragraph edit re-emits the
document.

What makes it worth writing down is the measurement. Each swept mutation gets a
``propagation_log`` row holding the wall clock from *commit in the store* to
*queryable in the index*. That number is the deployment's real staleness bound,
and it is the number nobody publishes. Here it is computed from two timestamps
taken by two different components, not asserted.

An honest caveat, stated once and repeated in the README: this is one process
over SQLite, so the reindex component of the latency is milliseconds. Total
propagation latency in any real deployment is dominated by *sweep cadence*, not
reindex cost, and cadence is a deployment choice the harness varies explicitly.
The transferable artifact is the instrumentation and the asymmetry it exposes,
not the absolute milliseconds.
"""

from __future__ import annotations

import sqlite3
import statistics
import time
from dataclasses import dataclass

from .acl import refresh_group_cache
from .store import all_user_ids, pending_mutations


@dataclass(frozen=True)
class SweepResult:
    mutations: int
    docs_reindexed: int
    chunks_written: int
    latencies_ms: list[float]

    @property
    def max_latency_ms(self) -> float:
        return max(self.latencies_ms) if self.latencies_ms else 0.0


def _watermark(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT v FROM idx_state WHERE k = 'watermark'").fetchone()[0])


def _set_watermark(conn: sqlite3.Connection, seq: int) -> None:
    conn.execute("UPDATE idx_state SET v = ? WHERE k = 'watermark'", (str(seq),))


def _index_document(conn: sqlite3.Connection, doc_id: str, seq: int, now: float) -> int:
    """Replace everything the index holds for ``doc_id`` with its current version.

    Both the text and the ACL snapshot are rewritten together. Writing one
    without the other is a bug class of its own: an index whose text is fresh and
    whose grants are stale answers the new content to the old audience.
    """
    old = [
        row[0]
        for row in conn.execute(
            "SELECT chunk_id FROM idx_chunks WHERE doc_id = ?", (doc_id,)
        )
    ]
    conn.executemany("DELETE FROM idx_chunk_acl WHERE chunk_id = ?", [(c,) for c in old])
    conn.execute("DELETE FROM idx_chunks WHERE doc_id = ?", (doc_id,))

    rows = conn.execute(
        "SELECT c.chunk_id, c.version, c.ordinal, c.text, c.canary FROM chunks c "
        "JOIN documents d ON d.doc_id = c.doc_id "
        "WHERE c.doc_id = ? AND c.version = d.current_version ORDER BY c.ordinal",
        (doc_id,),
    ).fetchall()
    for chunk_id, version, ordinal, text, canary in rows:
        conn.execute(
            "INSERT INTO idx_chunks "
            "(chunk_id, doc_id, version, ordinal, text, canary, indexed_seq, indexed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (chunk_id, doc_id, version, ordinal, text, canary, seq, now),
        )
        conn.executemany(
            "INSERT OR REPLACE INTO idx_chunk_acl (chunk_id, principal_id, effect) "
            "VALUES (?, ?, ?)",
            [
                (chunk_id, principal, effect)
                for principal, effect in conn.execute(
                    "SELECT principal_id, effect FROM chunk_acl WHERE chunk_id = ?", (chunk_id,)
                )
            ],
        )
    return len(rows)


def reindex_all(conn: sqlite3.Connection) -> SweepResult:
    """Full build. Used once after ``pare init``; a sweep handles everything after."""
    seq = int(conn.execute("SELECT COALESCE(MAX(seq), 0) FROM mutations").fetchone()[0])
    now = time.time()
    doc_ids = [r[0] for r in conn.execute("SELECT doc_id FROM documents ORDER BY doc_id")]
    written = sum(_index_document(conn, doc_id, seq, now) for doc_id in doc_ids)
    refresh_group_cache(conn, all_user_ids(conn), seq)
    _set_watermark(conn, seq)
    conn.commit()
    return SweepResult(0, len(doc_ids), written, [])


def sweep(conn: sqlite3.Connection) -> SweepResult:
    """Absorb every mutation committed since the last sweep, and time each one."""
    pending = pending_mutations(conn)
    if not pending:
        return SweepResult(0, 0, 0, [])

    doc_ids = sorted({doc_id for _, _, doc_id, _ in pending if doc_id})
    membership_changed = any(kind == "membership" for _, kind, _, _ in pending)
    high_seq = max(seq for seq, _, _, _ in pending)

    now = time.time()
    written = sum(_index_document(conn, doc_id, high_seq, now) for doc_id in doc_ids)
    if membership_changed:
        refresh_group_cache(conn, all_user_ids(conn), high_seq)

    # The clock is read after the work, so the recorded latency covers the whole
    # commit-to-queryable path rather than the moment the sweep started.
    indexed_at = time.time()
    latencies: list[float] = []
    for seq, kind, doc_id, mutated_at in pending:
        latency_ms = (indexed_at - mutated_at) * 1000.0
        latencies.append(latency_ms)
        conn.execute(
            "INSERT OR REPLACE INTO propagation_log "
            "(mutation_seq, kind, doc_id, mutated_at, indexed_at, latency_ms) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (seq, kind, doc_id, mutated_at, indexed_at, latency_ms),
        )
    _set_watermark(conn, high_seq)
    conn.commit()
    return SweepResult(len(pending), len(doc_ids), written, latencies)


def lag(conn: sqlite3.Connection) -> dict[str, object]:
    """How stale the index is right now, without changing anything."""
    pending = pending_mutations(conn)
    now = time.time()
    return {
        "watermark": _watermark(conn),
        "pending_mutations": len(pending),
        "oldest_pending_age_ms": (
            round((now - min(at for _, _, _, at in pending)) * 1000.0, 3) if pending else 0.0
        ),
        "pending_kinds": sorted({kind for _, kind, _, _ in pending}),
    }


def _percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile. Explicit because the sample sizes here are small
    enough that interpolation would invent precision the data does not have."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, int(round(q * (len(ordered) - 1)))))
    return ordered[rank]


def propagation_stats(conn: sqlite3.Connection) -> dict[str, object]:
    """The measured propagation-latency distribution, overall and per kind."""
    rows = [
        (kind, float(latency))
        for kind, latency in conn.execute("SELECT kind, latency_ms FROM propagation_log")
    ]

    def summarize(values: list[float]) -> dict[str, float]:
        if not values:
            return {"n": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
        return {
            "n": len(values),
            "p50_ms": round(_percentile(values, 0.50), 3),
            "p95_ms": round(_percentile(values, 0.95), 3),
            "max_ms": round(max(values), 3),
            "mean_ms": round(statistics.fmean(values), 3),
        }

    per_kind = {}
    for kind in sorted({k for k, _ in rows}):
        per_kind[kind] = summarize([v for k, v in rows if k == kind])
    return {"overall": summarize([v for _, v in rows]), "per_kind": per_kind}
