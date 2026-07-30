"""Mutations against the authoritative store.

Every function here does two things: it changes the truth, and it appends to the
``mutations`` log with a wall-clock timestamp. Nothing touches the index — that
is the indexer's job, and the gap between the two is the quantity this project
exists to measure.

The four mutation kinds are not interchangeable. They propagate by different
routes and therefore have different consistency properties, which is the central
finding of the project:

===============  =========================  ==============================
kind             reaches a query through    consistency
===============  =========================  ==============================
``content``      the index's chunk text     eventual, measured
``grant``        the index's ACL snapshot    eventual, measured
``revoke``       the index's ACL snapshot    eventual — *but* ``strict``
                                            rechecks the store, so the
                                            effective window is zero
``membership``   live resolution per query   immediate, unless cached
===============  =========================  ==============================
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterable, Sequence


def _log(conn: sqlite3.Connection, kind: str, doc_id: str | None, detail: str) -> int:
    """Append to the mutation log and return the assigned sequence number.

    The timestamp is taken as late as possible so the measured latency includes
    the store write itself, not just the indexer.
    """
    cur = conn.execute(
        "INSERT INTO mutations (kind, doc_id, detail, at) VALUES (?, ?, ?, ?)",
        (kind, doc_id, detail, time.time()),
    )
    return int(cur.lastrowid)


def current_version(conn: sqlite3.Connection, doc_id: str) -> int:
    row = conn.execute(
        "SELECT current_version FROM documents WHERE doc_id = ?", (doc_id,)
    ).fetchone()
    if row is None:
        raise KeyError(f"no such document: {doc_id}")
    return int(row[0])


def update_content(
    conn: sqlite3.Connection, doc_id: str, chunk_texts: Sequence[str]
) -> tuple[int, int]:
    """Publish a new version of ``doc_id``. Returns ``(version, mutation_seq)``.

    Old versions are kept. That is what makes "the answer cited a superseded
    version" a detectable event rather than a suspicion, and it is why the
    freshness checker can name the exact version an answer should have used.

    Per-chunk ACL overrides are carried forward by ordinal. An editor who
    reorders paragraphs would therefore move the exec-only grant, which is a real
    hazard in real systems; the honest note is that ordinal is the only stable
    identity a plain-text revision gives us.
    """
    old_version = current_version(conn, doc_id)
    new_version = old_version + 1
    overrides = {
        ordinal: bool(flag)
        for ordinal, flag in conn.execute(
            "SELECT ordinal, acl_override FROM chunks WHERE doc_id = ? AND version = ?",
            (doc_id, old_version),
        )
    }
    seq = _log(conn, "content", doc_id, f"v{old_version} -> v{new_version}")
    now = time.time()
    conn.execute(
        "INSERT INTO doc_versions (doc_id, version, created_seq, created_at) VALUES (?, ?, ?, ?)",
        (doc_id, new_version, seq, now),
    )
    for ordinal, text in enumerate(chunk_texts):
        chunk_id = f"{doc_id}:{new_version}:{ordinal}"
        canary = _extract_canary(text)
        override = overrides.get(ordinal, False)
        conn.execute(
            "INSERT OR REPLACE INTO chunks "
            "(chunk_id, doc_id, version, ordinal, text, canary, acl_override) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (chunk_id, doc_id, new_version, ordinal, text, canary, int(override)),
        )
        if override:
            source = f"{doc_id}:{old_version}:{ordinal}"
            rows = conn.execute(
                "SELECT principal_id, effect FROM chunk_acl WHERE chunk_id = ?", (source,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT principal_id, effect FROM doc_acl WHERE doc_id = ?", (doc_id,)
            ).fetchall()
        conn.executemany(
            "INSERT OR REPLACE INTO chunk_acl (chunk_id, principal_id, effect) VALUES (?, ?, ?)",
            [(chunk_id, principal, effect) for principal, effect in rows],
        )
    conn.execute(
        "UPDATE documents SET current_version = ? WHERE doc_id = ?", (new_version, doc_id)
    )
    conn.commit()
    return new_version, seq


def _extract_canary(text: str) -> str | None:
    """Recover the ``Marker XXXX-NAME`` token from a chunk body, if present."""
    for word in text.replace(".", " ").split():
        if word.count("-") >= 1 and word.upper() == word and any(ch.isdigit() for ch in word):
            return word
    return None


def grant(conn: sqlite3.Connection, doc_id: str, principal_id: str) -> int:
    """Grant ``principal_id`` read access to ``doc_id`` and its inheriting chunks."""
    seq = _log(conn, "grant", doc_id, f"allow {principal_id}")
    conn.execute(
        "INSERT OR REPLACE INTO doc_acl (doc_id, principal_id, effect) VALUES (?, ?, 'allow')",
        (doc_id, principal_id),
    )
    version = current_version(conn, doc_id)
    conn.executemany(
        "INSERT OR REPLACE INTO chunk_acl (chunk_id, principal_id, effect) VALUES (?, ?, 'allow')",
        [
            (row[0], principal_id)
            for row in conn.execute(
                "SELECT chunk_id FROM chunks "
                "WHERE doc_id = ? AND version = ? AND acl_override = 0",
                (doc_id, version),
            )
        ],
    )
    conn.commit()
    return seq


def revoke(conn: sqlite3.Connection, doc_id: str, principal_id: str) -> int:
    """Remove ``principal_id``'s grant on ``doc_id`` and its inheriting chunks.

    Note what is *not* here: any attempt to reach into the index. The revoke
    returns as soon as the truth has changed, which is exactly the position a
    real system is in — and exactly why a query must not trust the index alone.
    """
    seq = _log(conn, "revoke", doc_id, f"remove allow {principal_id}")
    conn.execute(
        "DELETE FROM doc_acl WHERE doc_id = ? AND principal_id = ? AND effect = 'allow'",
        (doc_id, principal_id),
    )
    version = current_version(conn, doc_id)
    conn.executemany(
        "DELETE FROM chunk_acl WHERE chunk_id = ? AND principal_id = ? AND effect = 'allow'",
        [
            (row[0], principal_id)
            for row in conn.execute(
                "SELECT chunk_id FROM chunks "
                "WHERE doc_id = ? AND version = ? AND acl_override = 0",
                (doc_id, version),
            )
        ],
    )
    conn.commit()
    return seq


def remove_membership(conn: sqlite3.Connection, group_id: str, member_id: str) -> int:
    """Take ``member_id`` out of ``group_id``."""
    seq = _log(conn, "membership", None, f"remove {member_id} from {group_id}")
    conn.execute(
        "DELETE FROM memberships WHERE group_id = ? AND member_id = ?", (group_id, member_id)
    )
    conn.commit()
    return seq


def add_membership(
    conn: sqlite3.Connection, group_id: str, member_id: str, member_kind: str = "user"
) -> int:
    seq = _log(conn, "membership", None, f"add {member_id} to {group_id}")
    conn.execute(
        "INSERT OR REPLACE INTO memberships (group_id, member_id, member_kind) VALUES (?, ?, ?)",
        (group_id, member_id, member_kind),
    )
    conn.commit()
    return seq


# --------------------------------------------------------------------- reading


def all_user_ids(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute("SELECT user_id FROM users ORDER BY user_id")]


def user_tier(conn: sqlite3.Connection, user_id: str) -> str:
    row = conn.execute("SELECT tier FROM users WHERE user_id = ?", (user_id,)).fetchone()
    return row[0] if row else "unknown"


def canary_owner(conn: sqlite3.Connection) -> dict[str, str]:
    """``canary -> chunk_id``, over every version ever published."""
    return {
        canary: chunk_id
        for chunk_id, canary in conn.execute(
            "SELECT chunk_id, canary FROM chunks WHERE canary IS NOT NULL"
        )
    }


def current_chunk_ids(conn: sqlite3.Connection) -> set[str]:
    """Chunks belonging to the current version of their document."""
    return {
        row[0]
        for row in conn.execute(
            "SELECT c.chunk_id FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
            "WHERE c.version = d.current_version"
        )
    }


def pending_mutations(conn: sqlite3.Connection) -> list[tuple[int, str, str | None, float]]:
    watermark = int(
        conn.execute("SELECT v FROM idx_state WHERE k = 'watermark'").fetchone()[0]
    )
    return [
        (int(seq), kind, doc_id, float(at))
        for seq, kind, doc_id, at in conn.execute(
            "SELECT seq, kind, doc_id, at FROM mutations WHERE seq > ? ORDER BY seq",
            (watermark,),
        )
    ]


def snapshot_memberships(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    return [
        (g, m, k)
        for g, m, k in conn.execute(
            "SELECT group_id, member_id, member_kind FROM memberships"
        )
    ]


def restore_memberships(
    conn: sqlite3.Connection, rows: Iterable[tuple[str, str, str]]
) -> None:
    """Put the directory back. Used by the harnesses to isolate scenarios."""
    conn.execute("DELETE FROM memberships")
    conn.executemany(
        "INSERT INTO memberships (group_id, member_id, member_kind) VALUES (?, ?, ?)",
        list(rows),
    )
    conn.commit()
