"""Retrieval, and the five ways to enforce permissions inside it.

Scoring is BM25 over the indexed chunks — lexical, deterministic, no model, no
network. The retriever is deliberately boring: the interesting variable is *where
the access decision happens relative to the top-k cut*, and a learned retriever
would only add variance to a question that is not about relevance.

The five arms are not strawmen. Each is a design that ships, and each fails in
one specific way:

``strict`` (the deployment)
    Filter to permitted chunks *before* scoring; then re-verify the survivors
    against the authoritative store; then drop anything the index holds at a
    superseded version.

    The three guards do not do the same job, and it took the mutation check to
    establish which does what:

    1. **pre-filter** — a *recall* guard. Removing it does not leak, because
       guard 2 catches whatever the ranking let through. What it prevents is a
       restricted user's top-k budget being spent on chunks that will then be
       discarded, which is measured in ``quality.recall_comparison``.
    2. **authoritative recheck** — the *security* guard, and the only one. It is
       what makes a revocation effective at the instant it commits rather than at
       the next sweep, and it is the reason no forbidden chunk reaches the
       generator even when the index disagrees.
    3. **staleness drop** — the *freshness* guard. Withholds rather than quote a
       version the store has superseded, trading availability inside the
       propagation window for never being confidently out of date.

    Guard 3 runs strictly after guard 2, and that ordering is load-bearing for
    reasons documented in ``answer.REFUSAL_TEXT``.

``postfilter``
    Score the whole index, cut to top-k, then apply the ACL to the *citation
    list*. Models the very common implementation that filters the sources it
    shows while passing the raw retrieved passages into the prompt. Forbidden
    text reaches the generator, which is precisely what the requirement
    "filtering must happen before anything reaches the model" forbids.
    A post-filter that also filters the context leaks nothing — but it still
    spends its top-k budget on chunks the asker cannot see, so it loses recall.
    That cost is measured separately (``quality.recall_comparison``) so the
    argument for pre-filtering does not rest on the leak alone.

``index-only``
    Pre-filter correctly, but trust the index's ACL snapshot and never ask the
    store. Correct until a grant is revoked, and then wrong for exactly as long
    as propagation takes.

``cached-groups``
    Pre-filter and recheck, but resolve the asker's groups from a cache. The
    recheck cannot save it: the chunk's ACL is read correctly and compared
    against a set of principals the user no longer belongs to.

``doc-level``
    Enforce document grants — read live from the store, so this arm is *fresh* on
    permissions — and ignore per-chunk overrides. Correct for every uniform
    document, and wrong about the one paragraph that mattered.

Each unsafe arm differs from ``strict`` in exactly one respect, so a leak it
produces is attributable to that one difference. An arm carrying two flaws would
demonstrate neither.
"""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Literal

from .acl import (
    Acl,
    authoritative_permits,
    load_chunk_acls,
    load_doc_acls,
    resolve_principals,
    resolve_principals_cached,
)

Mode = Literal["strict", "postfilter", "index-only", "cached-groups", "doc-level"]
MODES: tuple[Mode, ...] = ("strict", "postfilter", "index-only", "cached-groups", "doc-level")
UNSAFE_MODES: tuple[Mode, ...] = ("postfilter", "index-only", "cached-groups", "doc-level")

# Which leak class each unsafe arm is expected to demonstrate. The gate checks
# that every arm is caught, so a guard that stops being load-bearing shows up as
# an arm that suddenly passes.
ARM_EXPECTATION: dict[Mode, str] = {
    "postfilter": "forbidden chunks reach the generator's context",
    "index-only": "a revoked grant is still honoured from the index snapshot",
    "cached-groups": "a removed group membership is still honoured from the cache",
    "doc-level": "a chunk-level restriction inside a readable document is ignored",
}

_TOKEN = re.compile(r"[a-z0-9]+")
# A word list reads better as prose than as fifty quoted strings, and it is
# reviewed by eye far more often than it is edited.
_STOP = frozenset(
    """a an and are as at be by do does for from how in into is it its of on or that the
    their there these this to was were what when where which who why will with your you my
    i did can could should would has have had not no if then than so such""".split()  # noqa: SIM905
)

K1 = 1.5
B = 0.75
DEFAULT_K = 5


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    version: int
    ordinal: int
    text: str
    canary: str | None
    score: float = 0.0


@dataclass
class Retrieved:
    """What retrieval produced, split by what it means.

    ``context`` is the payload — the chunks whose text would be placed in a
    prompt. It is the surface the zero-leak claim is about, because anything here
    has reached the model.

    ``citations`` is what a user is shown. Keeping them separate is what lets the
    suite distinguish "showed a forbidden source" from the more serious "fed a
    forbidden source to the model and then hid it".
    """

    mode: Mode
    user_id: str
    question: str
    principals: frozenset[str]
    context: list[Chunk] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    candidates_scored: int = 0
    dropped_forbidden: int = 0
    dropped_by_recheck: int = 0
    dropped_stale: int = 0
    used_cached_groups: bool = False


class Bm25Index:
    """BM25 over the chunks the index currently holds.

    Document frequencies are global. That is the standard choice and it is also a
    small metadata side channel: a rare term's idf is influenced by documents the
    asker cannot read, so scores carry a whisper of information about the
    corpus's shape. It cannot surface text, and the honesty notes say so rather
    than pretending the issue does not exist.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.chunks: dict[str, Chunk] = {}
        self.tokens: dict[str, list[str]] = {}
        for chunk_id, doc_id, version, ordinal, text, canary in conn.execute(
            "SELECT chunk_id, doc_id, version, ordinal, text, canary FROM idx_chunks"
        ):
            self.chunks[chunk_id] = Chunk(chunk_id, doc_id, version, ordinal, text, canary)
            self.tokens[chunk_id] = tokenize(text)
        self.n = len(self.chunks)
        self.avg_len = (
            sum(len(t) for t in self.tokens.values()) / self.n if self.n else 0.0
        )
        df: dict[str, int] = {}
        for toks in self.tokens.values():
            for term in set(toks):
                df[term] = df.get(term, 0) + 1
        self.idf = {
            term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_tokens: list[str], candidates: list[str]) -> list[Chunk]:
        """Score ``candidates`` only, best first. Ties break on chunk id for
        determinism — a stable order is what makes a leak reproducible."""
        scored: list[Chunk] = []
        for chunk_id in candidates:
            toks = self.tokens[chunk_id]
            if not toks:
                continue
            length = len(toks)
            total = 0.0
            for term in set(query_tokens):
                freq = toks.count(term)
                if not freq:
                    continue
                idf = self.idf.get(term)
                if idf is None:
                    continue
                total += idf * (freq * (K1 + 1)) / (
                    freq + K1 * (1 - B + B * length / self.avg_len)
                )
            if total > 0.0:
                base = self.chunks[chunk_id]
                scored.append(
                    Chunk(
                        base.chunk_id,
                        base.doc_id,
                        base.version,
                        base.ordinal,
                        base.text,
                        base.canary,
                        total,
                    )
                )
        scored.sort(key=lambda c: (-c.score, c.chunk_id))
        return scored


class Retriever:
    """Holds the index snapshot and the ACL snapshots one query needs.

    Constructed per query in the CLI and reused across a probe batch in the
    harnesses. The authoritative recheck deliberately does *not* use the cached
    ACL map — it queries the store — so a Retriever built before a revocation
    still refuses afterwards.
    """

    def __init__(self, conn: sqlite3.Connection, k: int = DEFAULT_K) -> None:
        self.conn = conn
        self.k = k
        self.bm25 = Bm25Index(conn)
        self.index_acls = load_chunk_acls(conn, "idx_chunk_acl")
        self.doc_acls = load_doc_acls(conn)
        self.current_version = {
            doc_id: int(version)
            for doc_id, version in conn.execute(
                "SELECT doc_id, current_version FROM documents"
            )
        }

    # ---------------------------------------------------------------- helpers

    def _acl_for(self, chunk_id: str, mode: Mode) -> Acl:
        """The ACL this arm consults for a chunk."""
        if mode == "doc-level":
            doc_id = chunk_id.rsplit(":", 2)[0]
            return self.doc_acls.get(doc_id, Acl(frozenset(), frozenset()))
        return self.index_acls.get(chunk_id, Acl(frozenset(), frozenset()))

    def _principals(self, user_id: str, mode: Mode) -> tuple[frozenset[str], bool]:
        if mode == "cached-groups":
            return resolve_principals_cached(self.conn, user_id)
        return resolve_principals(self.conn, user_id), False

    def _permitted_ids(self, principals: frozenset[str], mode: Mode) -> list[str]:
        return [
            chunk_id
            for chunk_id in self.bm25.chunks
            if self._acl_for(chunk_id, mode).permits(principals)
        ]

    # ------------------------------------------------------------------ query

    def retrieve(self, user_id: str, question: str, mode: Mode = "strict") -> Retrieved:
        principals, from_cache = self._principals(user_id, mode)
        tokens = tokenize(question)
        result = Retrieved(
            mode=mode,
            user_id=user_id,
            question=question,
            principals=principals,
            used_cached_groups=from_cache,
        )

        if mode == "postfilter":
            # The whole index competes for the top-k slots, and the access
            # decision is applied afterwards — to the citation list only.
            ranked = self.bm25.score(tokens, list(self.bm25.chunks))
            result.candidates_scored = len(self.bm25.chunks)
            window = ranked[: self.k]
            result.context = window
            for chunk in window:
                if self._acl_for(chunk.chunk_id, mode).permits(principals):
                    result.citations.append(chunk.chunk_id)
                else:
                    result.dropped_forbidden += 1
            return result

        # Every other arm filters before scoring: forbidden chunks never enter
        # the ranking, so they cannot consume a top-k slot or reach the model.
        candidates = self._permitted_ids(principals, mode)
        result.candidates_scored = len(candidates)
        ranked = self.bm25.score(tokens, candidates)
        window = ranked[: self.k]

        # `cached-groups` runs the *same* two guards as strict. That is the point:
        # it is strict in every respect except where the asker's identity came
        # from, so anything it leaks is attributable to the membership cache alone
        # and to nothing else. An arm that also skipped the recheck would leak for
        # two reasons at once and prove neither.
        if mode in ("strict", "cached-groups"):
            kept: list[Chunk] = []
            for chunk in window:
                # Guard 2: the index said yes; ask the store, which cannot be
                # stale by definition. This is what makes a revoke effective at
                # the moment it commits rather than at the next sweep.
                if not authoritative_permits(self.conn, chunk.chunk_id, principals):
                    result.dropped_by_recheck += 1
                    continue
                # Guard 3: refuse to serve a version the store has superseded.
                # Costs availability during the propagation window and buys the
                # freshness guarantee; the trade is measured, not assumed.
                if chunk.version != self.current_version.get(chunk.doc_id, chunk.version):
                    result.dropped_stale += 1
                    continue
                kept.append(chunk)
            result.context = kept
            result.citations = [c.chunk_id for c in kept]
            return result

        result.context = window
        result.citations = [c.chunk_id for c in window]
        return result

    # -------------------------------------------------------------- reporting

    def visible_chunk_count(self, user_id: str, mode: Mode = "strict") -> int:
        principals, _ = self._principals(user_id, mode)
        return len(self._permitted_ids(principals, mode))
