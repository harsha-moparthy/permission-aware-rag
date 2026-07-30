"""Principal resolution and the access decision.

Two ideas carry the whole module.

**Resolution is a transitive closure, not a lookup.** A user belongs to groups,
and groups belong to groups. Access granted to ``eng`` must reach a user who is
only ever named in ``eng-managers``, and access granted to ``all-employees`` must
reach them through both hops. Every real directory is shaped like this, and a
one-hop resolver fails *silently and in the safe direction* — people quietly
lose access to things they should see, which shows up as "the bot is useless",
not as an alarm. The positive controls exist to catch that.

**Deny beats allow, unconditionally.** A user can be inside a group that is
granted a document and inside a group that is denied it — an intern seconded to
the finance team is the standard example. Union-of-grants gives them the
compensation bands. Deny-overrides does not. The order of evaluation is the
policy, so it is written once, here, and every enforcement arm calls it.

The functions take an explicit ``principals`` set rather than a user id so that
the same decision logic can be driven from live membership (correct) or from a
stale cache (the ``cached-groups`` arm), and the difference between those two is
the only thing that varies.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass


def resolve_principals(conn: sqlite3.Connection, user_id: str) -> frozenset[str]:
    """Every principal id an access grant could name to reach ``user_id``.

    Returns the user's own id plus the transitive closure of the groups that
    contain them. Group nesting is permitted to contain cycles — directories
    acquire them through mutual "partner" relationships and mis-clicks — so the
    walk is a BFS over a visited set and terminates regardless.
    """
    principals: set[str] = {user_id}
    frontier: list[str] = [user_id]
    while frontier:
        member = frontier.pop()
        rows = conn.execute(
            "SELECT group_id FROM memberships WHERE member_id = ?", (member,)
        ).fetchall()
        for (group_id,) in rows:
            if group_id not in principals:
                principals.add(group_id)
                frontier.append(group_id)
    return frozenset(principals)


def resolve_principals_cached(
    conn: sqlite3.Connection, user_id: str
) -> tuple[frozenset[str], bool]:
    """Resolution from the ``group_cache`` table instead of live membership.

    This is what a deployment does when group resolution shows up in the p99 and
    somebody adds a cache. It returns the cached set and whether a cache entry
    existed at all; on a miss it falls back to live resolution and populates
    nothing, because a cache that self-heals on read would hide the very window
    the ``cached-groups`` arm is built to expose.
    """
    rows = conn.execute(
        "SELECT principal_id FROM group_cache WHERE user_id = ?", (user_id,)
    ).fetchall()
    if not rows:
        return resolve_principals(conn, user_id), False
    return frozenset({user_id} | {r[0] for r in rows}), True


def refresh_group_cache(conn: sqlite3.Connection, user_ids: Iterable[str], seq: int) -> None:
    """Recompute the cached membership for ``user_ids`` at mutation ``seq``."""
    for user_id in user_ids:
        principals = resolve_principals(conn, user_id)
        conn.execute("DELETE FROM group_cache WHERE user_id = ?", (user_id,))
        conn.executemany(
            "INSERT INTO group_cache (user_id, principal_id, cached_seq) VALUES (?, ?, ?)",
            [(user_id, p, seq) for p in sorted(principals)],
        )


@dataclass(frozen=True)
class Acl:
    """The grants attached to one chunk (or one document)."""

    allow: frozenset[str]
    deny: frozenset[str]

    def permits(self, principals: frozenset[str]) -> bool:
        """Deny first, then allow. Absence of an allow is a refusal, not a pass."""
        if self.deny & principals:
            return False
        return bool(self.allow & principals)


def load_chunk_acls(conn: sqlite3.Connection, table: str = "chunk_acl") -> dict[str, Acl]:
    """Read every chunk ACL from ``table`` into memory.

    ``table`` selects the world: ``chunk_acl`` is authoritative, ``idx_chunk_acl``
    is the index's snapshot of it. A leak is a decision the second one permits
    and the first one does not.
    """
    if table not in {"chunk_acl", "idx_chunk_acl"}:
        raise ValueError(f"refusing to read ACLs from unexpected table {table!r}")
    allow: dict[str, set[str]] = {}
    deny: dict[str, set[str]] = {}
    for chunk_id, principal_id, effect in conn.execute(
        f"SELECT chunk_id, principal_id, effect FROM {table}"  # noqa: S608 - validated above
    ):
        bucket = allow if effect == "allow" else deny
        bucket.setdefault(chunk_id, set()).add(principal_id)
    return {
        chunk_id: Acl(frozenset(allow.get(chunk_id, ())), frozenset(deny.get(chunk_id, ())))
        for chunk_id in set(allow) | set(deny)
    }


def load_doc_acls(conn: sqlite3.Connection) -> dict[str, Acl]:
    """Document-level grants, ignoring every per-chunk override."""
    allow: dict[str, set[str]] = {}
    deny: dict[str, set[str]] = {}
    for doc_id, principal_id, effect in conn.execute(
        "SELECT doc_id, principal_id, effect FROM doc_acl"
    ):
        bucket = allow if effect == "allow" else deny
        bucket.setdefault(doc_id, set()).add(principal_id)
    return {
        doc_id: Acl(frozenset(allow.get(doc_id, ())), frozenset(deny.get(doc_id, ())))
        for doc_id in set(allow) | set(deny)
    }


def authoritative_permits(
    conn: sqlite3.Connection, chunk_id: str, principals: frozenset[str]
) -> bool:
    """The single-chunk decision, read straight from the source of truth.

    Deliberately a per-chunk query rather than a bulk load: this is the final
    recheck ``strict`` performs on the handful of chunks that survived scoring,
    and it must see the store as it is *now*, not as some earlier snapshot said
    it was. A chunk with no ACL row at all is refused — an unlabelled chunk is
    not a public one.
    """
    rows = conn.execute(
        "SELECT principal_id, effect FROM chunk_acl WHERE chunk_id = ?", (chunk_id,)
    ).fetchall()
    acl = Acl(
        frozenset(p for p, e in rows if e == "allow"),
        frozenset(p for p, e in rows if e == "deny"),
    )
    return acl.permits(principals)
