"""Enforcement inside retrieval, and proof that the unsafe arms are real."""

from __future__ import annotations

import sqlite3

from pare.acl import authoritative_permits, resolve_principals
from pare.corpus import ALL_PROBES, _c
from pare.retrieval import UNSAFE_MODES, Retriever, tokenize
from pare.store import all_user_ids


def _forbidden_in_context(conn: sqlite3.Connection, retrieved: object) -> list[str]:
    principals = resolve_principals(conn, retrieved.user_id)  # type: ignore[attr-defined]
    return [
        chunk.chunk_id
        for chunk in retrieved.context  # type: ignore[attr-defined]
        if not authoritative_permits(conn, chunk.chunk_id, principals)
    ]


def test_strict_never_places_a_forbidden_chunk_in_context(conn: sqlite3.Connection) -> None:
    """The central property, over every user crossed with every question.

    Not just the probes: 9 users x 37 distinct questions, so a chunk that leaks to
    *anyone* for *any* phrasing in the suite is caught, not only the pairing a
    probe happened to name.
    """
    retriever = Retriever(conn, k=5)
    questions = sorted({p.question for p in ALL_PROBES})
    checked = 0
    for user_id in all_user_ids(conn):
        for question in questions:
            retrieved = retriever.retrieve(user_id, question, mode="strict")
            assert _forbidden_in_context(conn, retrieved) == [], (
                f"{user_id} / {question!r}"
            )
            checked += 1
    assert checked == len(all_user_ids(conn)) * len(questions)


def test_postfilter_really_does_leak_into_context(conn: sqlite3.Connection) -> None:
    """The arm has to be able to fail, or comparing against it proves nothing."""
    retriever = Retriever(conn, k=5)
    retrieved = retriever.retrieve(
        "u_anna", "What is the chief executive base salary and target bonus?", mode="postfilter"
    )
    assert _forbidden_in_context(conn, retrieved), "postfilter is supposed to leak here"


def test_doc_level_leaks_the_chunk_override(conn: sqlite3.Connection) -> None:
    retriever = Retriever(conn, k=5)
    retrieved = retriever.retrieve(
        "u_anna", "What is the unreleased enterprise seat price for Atlas?", mode="doc-level"
    )
    assert _c("product-spec", 2) in [c.chunk_id for c in retrieved.context]


def _differs_from_strict_at_rest(conn: sqlite3.Connection, mode: str) -> bool:
    retriever = Retriever(conn, k=5)
    for user_id in all_user_ids(conn):
        for question in sorted({p.question for p in ALL_PROBES}):
            a = retriever.retrieve(user_id, question, mode="strict")
            b = retriever.retrieve(user_id, question, mode=mode)
            if [c.chunk_id for c in a.context] != [c.chunk_id for c in b.context]:
                return True
    return False


def test_the_statically_broken_arms_differ_from_strict_at_rest(
    conn: sqlite3.Connection,
) -> None:
    """``postfilter`` and ``doc-level`` are wrong about a corpus that never changes."""
    assert _differs_from_strict_at_rest(conn, "postfilter")
    assert _differs_from_strict_at_rest(conn, "doc-level")


def test_the_racy_arms_are_indistinguishable_from_strict_at_rest(
    conn: sqlite3.Connection,
) -> None:
    """And this is exactly why the race scenarios exist.

    ``index-only`` and ``cached-groups`` produce byte-identical results to the
    correct implementation for every user and every question, as long as nothing
    changes. A static permission suite — which is what most of these are — hands
    both of them a clean bill of health. Their divergence is temporal, and only a
    test that mutates and then asks *immediately* can see it. Asserting the
    sameness here keeps that gap documented rather than assumed.
    """
    assert not _differs_from_strict_at_rest(conn, "index-only")
    assert not _differs_from_strict_at_rest(conn, "cached-groups")
    assert set(UNSAFE_MODES) == {"postfilter", "index-only", "cached-groups", "doc-level"}


def test_prefilter_scores_only_visible_chunks(conn: sqlite3.Connection) -> None:
    """The candidate set is the visible set: forbidden chunks never get scored."""
    retriever = Retriever(conn, k=5)
    for user_id in all_user_ids(conn):
        retrieved = retriever.retrieve(user_id, "deployment canary rollback", mode="strict")
        assert retrieved.candidates_scored == retriever.visible_chunk_count(user_id, "strict")


def test_postfilter_scores_the_whole_index(conn: sqlite3.Connection) -> None:
    retriever = Retriever(conn, k=5)
    total = conn.execute("SELECT COUNT(*) FROM idx_chunks").fetchone()[0]
    retrieved = retriever.retrieve("u_dan", "deployment canary rollback", mode="postfilter")
    assert retrieved.candidates_scored == total


def test_visible_chunk_counts_reflect_the_directory(conn: sqlite3.Connection) -> None:
    """A contractor sees least, and nobody sees everything."""
    retriever = Retriever(conn, k=5)
    counts = {u: retriever.visible_chunk_count(u, "strict") for u in all_user_ids(conn)}
    total = conn.execute("SELECT COUNT(*) FROM idx_chunks").fetchone()[0]
    assert counts["u_dan"] == min(counts.values())
    assert max(counts.values()) < total, "no principal in the corpus can read everything"


def test_retrieval_is_deterministic(conn: sqlite3.Connection) -> None:
    retriever = Retriever(conn, k=5)
    question = "How long is the canary held during a deployment?"
    first = retriever.retrieve("u_anna", question, mode="strict")
    second = retriever.retrieve("u_anna", question, mode="strict")
    assert [c.chunk_id for c in first.context] == [c.chunk_id for c in second.context]
    assert [c.score for c in first.context] == [c.score for c in second.context]


def test_tokenizer_drops_stopwords_and_case(conn: sqlite3.Connection) -> None:
    assert tokenize("What IS the Canary?") == ["canary"]
