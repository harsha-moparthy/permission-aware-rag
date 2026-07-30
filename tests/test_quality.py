"""Per-tier quality, and the retrieval cost of post-filtering."""

from __future__ import annotations

import sqlite3

from pare.quality import per_tier, recall_comparison


def test_every_tier_gets_what_it_is_entitled_to(conn: sqlite3.Connection) -> None:
    """Restricted tiers see less; they must still be answered about what they see."""
    result = per_tier(conn, "strict")
    assert result["tiers"], "no tiers measured"
    for row in result["tiers"]:
        assert row["answer_rate"] == 1.0, row["tier"]
        assert row["gold_cited"] == row["probes"], row["tier"]


def test_visible_corpus_size_tracks_the_directory(conn: sqlite3.Connection) -> None:
    """The number that explains any future per-tier gap."""
    rows = {row["tier"]: row["visible_chunks"] for row in per_tier(conn, "strict")["tiers"]}
    assert rows["contractor"] < rows["employee"] < rows["eng"]
    assert rows["contractor"] < rows["exec"]


def test_answers_are_traceable_to_their_citations(conn: sqlite3.Connection) -> None:
    grounded = per_tier(conn, "strict")["groundedness"]
    assert grounded["sentences"] > 0
    assert grounded["rate"] == 1.0


def test_postfilter_wastes_the_topk_budget(conn: sqlite3.Connection) -> None:
    """The cost that exists even if a post-filter leaks nothing.

    Forbidden chunks win slots and are then discarded, so a restricted user's
    window arrives at the generator partly empty. Measured on permitted questions
    only, so it is a pure retrieval-quality statement.
    """
    result = recall_comparison(conn)
    for entry in result["per_k"].values():
        assert entry["slots_spent_on_forbidden_chunks"] > 0
        assert entry["wasted_budget_fraction"] > 0.0


def test_prefiltering_never_retrieves_less_gold_than_postfiltering(
    conn: sqlite3.Connection,
) -> None:
    result = recall_comparison(conn)
    for entry in result["per_k"].values():
        assert entry["gold_in_context_prefilter"] >= entry["gold_cited_postfilter"]
