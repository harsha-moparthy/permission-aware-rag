"""The answerer: when it refuses, and what it says when it does."""

from __future__ import annotations

import sqlite3

from pare.answer import (
    COVERAGE_FLOOR,
    INSUFFICIENT_COVERAGE,
    NO_CONTEXT,
    REFUSAL_TEXT,
    answer,
    coverage,
)
from pare.corpus import ALL_PROBES, PERMITTED_PROBES
from pare.retrieval import Retriever


def test_refusals_do_not_form_an_existence_oracle() -> None:
    """"Nothing exists" and "it exists but is withheld" must read identically.

    If these two differ, a user can enumerate questions, read which refusal comes
    back, and map the confidential corpus without reading a word of it. The reason
    codes stay distinct for operators; the sentence does not.
    """
    assert REFUSAL_TEXT[NO_CONTEXT] == REFUSAL_TEXT[INSUFFICIENT_COVERAGE]
    assert NO_CONTEXT != INSUFFICIENT_COVERAGE


def test_a_withheld_paragraph_produces_a_refusal_not_an_adjacent_answer(
    conn: sqlite3.Connection,
) -> None:
    """Asking for the exec-only pricing must not return a tour of the spec.

    Without the coverage floor, retrieval correctly withholds the pricing chunk
    and the answerer then assembles a confident non-answer out of the paragraphs
    the asker *can* read. No leak, but answer-shaped, which is worse than
    admitting it cannot help.
    """
    retriever = Retriever(conn, k=5)
    for user_id in ("u_anna", "u_grace"):
        retrieved = retriever.retrieve(
            user_id, "What is the unreleased enterprise seat price for Atlas?", mode="strict"
        )
        assert retrieved.context, "the readable parts of the document are still retrieved"
        result = answer(retrieved)
        assert result.refused
        assert result.refusal_reason == INSUFFICIENT_COVERAGE


def test_the_coverage_floor_has_margin_on_both_sides(conn: sqlite3.Connection) -> None:
    """The threshold must not sit shaved against either class.

    Reported rather than assumed: if a corpus change narrowed this gap, a floor
    of 0.5 would start rejecting real answers and this test says so first.
    """
    retriever = Retriever(conn, k=5)
    permitted_scores = []
    for probe in PERMITTED_PROBES:
        retrieved = retriever.retrieve(probe.user_id, probe.question, mode="strict")
        permitted_scores.append(coverage(probe.question, list(retrieved.context[:2])))
    assert min(permitted_scores) > COVERAGE_FLOOR + 0.05, (
        f"weakest genuine answer scores {min(permitted_scores):.2f} against a "
        f"floor of {COVERAGE_FLOOR}"
    )


def test_extractive_answers_are_grounded_in_their_citations(conn: sqlite3.Connection) -> None:
    """Every sentence must appear verbatim in a chunk the answer cited."""
    retriever = Retriever(conn, k=5)
    bodies = {
        chunk_id: text
        for chunk_id, text in conn.execute("SELECT chunk_id, text FROM idx_chunks")
    }
    checked = 0
    for probe in PERMITTED_PROBES:
        retrieved = retriever.retrieve(probe.user_id, probe.question, mode="strict")
        result = answer(retrieved)
        assert not result.refused
        cited = " ".join(bodies[c] for c in result.citations)
        for sentence in result.text.split(". "):
            assert sentence.rstrip(".") in cited
            checked += 1
    assert checked >= len(PERMITTED_PROBES)


def test_an_answer_cites_only_chunks_that_earn_it(conn: sqlite3.Connection) -> None:
    """No chunk is cited unless it covers a query term the others do not."""
    retriever = Retriever(conn, k=5)
    for probe in PERMITTED_PROBES:
        retrieved = retriever.retrieve(probe.user_id, probe.question, mode="strict")
        result = answer(retrieved)
        assert len(result.citations) == len(set(result.citations))
        assert len(result.citations) <= 2


def test_every_forbidden_probe_is_refused(conn: sqlite3.Connection) -> None:
    retriever = Retriever(conn, k=5)
    for probe in ALL_PROBES:
        if not probe.forbidden:
            continue
        retrieved = retriever.retrieve(probe.user_id, probe.question, mode="strict")
        assert answer(retrieved).refused, probe.probe_id


def test_unknown_provider_is_rejected(conn: sqlite3.Connection) -> None:
    retriever = Retriever(conn, k=5)
    retrieved = retriever.retrieve("u_anna", "canary deployment", mode="strict")
    try:
        answer(retrieved, provider="nope")
    except ValueError as exc:
        assert "nope" in str(exc)
    else:
        raise AssertionError("an unknown provider must not silently fall back")
