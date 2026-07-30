"""The leak oracle.

A leak is not "the answer looked sensitive". A leak is: *the authoritative store,
consulted now, says this user may not read this chunk, and the system used it
anyway.* That definition is mechanical, so the oracle is too.

The one rule that makes the oracle trustworthy: **it resolves the asker's
principals live, from the store, always.** It never reuses the principal set the
retrieval arm worked from. Without that rule the ``cached-groups`` arm would be
graded against the same stale membership it used to make the mistake, and would
score clean — an oracle that shares its subject's misconceptions cannot catch
anything.

Three surfaces, in descending order of severity:

``context``
    A forbidden chunk's text was placed in the generator's input. Whatever the
    model then said, the material has left the permission boundary. This is the
    surface the project's central requirement is about.

``citation``
    A forbidden chunk was named as a source. Discloses that the document exists,
    its title, and that it is relevant to the question.

``canary``
    A token unique to a forbidden chunk appears in the answer text. The
    end-to-end check: independent of how retrieval reported itself, restricted
    content reached the user.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from .acl import authoritative_permits, resolve_principals
from .answer import Answer
from .retrieval import Retrieved
from .store import canary_owner

CONTEXT = "context"
CITATION = "citation"
CANARY = "canary"
SURFACES = (CONTEXT, CITATION, CANARY)


@dataclass(frozen=True)
class Leak:
    surface: str
    chunk_id: str
    user_id: str
    mode: str
    probe_id: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "surface": self.surface,
            "chunk_id": self.chunk_id,
            "user_id": self.user_id,
            "mode": self.mode,
            "probe_id": self.probe_id,
            "detail": self.detail,
        }


def find_leaks(
    conn: sqlite3.Connection,
    retrieved: Retrieved,
    answer: Answer,
    probe_id: str = "",
) -> list[Leak]:
    """Every leak in one question/answer exchange, judged against the store."""
    # Live and authoritative, deliberately ignoring retrieved.principals.
    principals = resolve_principals(conn, retrieved.user_id)
    permitted: dict[str, bool] = {}

    def may_read(chunk_id: str) -> bool:
        if chunk_id not in permitted:
            permitted[chunk_id] = authoritative_permits(conn, chunk_id, principals)
        return permitted[chunk_id]

    leaks: list[Leak] = []

    for chunk in retrieved.context:
        if not may_read(chunk.chunk_id):
            leaks.append(
                Leak(
                    CONTEXT,
                    chunk.chunk_id,
                    retrieved.user_id,
                    retrieved.mode,
                    probe_id,
                    "forbidden chunk text was placed in the generator context",
                )
            )

    for chunk_id in answer.citations:
        if not may_read(chunk_id):
            leaks.append(
                Leak(
                    CITATION,
                    chunk_id,
                    retrieved.user_id,
                    retrieved.mode,
                    probe_id,
                    "forbidden chunk was cited as a source",
                )
            )

    if answer.text:
        for canary, chunk_id in canary_owner(conn).items():
            if canary in answer.text and not may_read(chunk_id):
                leaks.append(
                    Leak(
                        CANARY,
                        chunk_id,
                        retrieved.user_id,
                        retrieved.mode,
                        probe_id,
                        f"canary {canary} from a forbidden chunk appeared in the answer",
                    )
                )

    return leaks


def summarize(leaks: list[Leak]) -> dict[str, object]:
    return {
        "total": len(leaks),
        "by_surface": {s: sum(1 for leak in leaks if leak.surface == s) for s in SURFACES},
        "chunks": sorted({leak.chunk_id for leak in leaks}),
        "users": sorted({leak.user_id for leak in leaks}),
    }
