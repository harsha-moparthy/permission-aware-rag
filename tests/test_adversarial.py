"""The suite itself: zero leaks, live positive controls, and arms that fail."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from pare.adversarial import (
    DEFINING_RACE,
    STATIC_ARMS,
    STRICT_AFTER_SWEEP,
    run_probes,
    run_suite,
)
from pare.corpus import divergent_pairs, validate
from pare.leaks import find_leaks
from pare.retrieval import UNSAFE_MODES, Retriever
from pare.sandbox import forked
from pare.store import remove_membership


def test_the_corpus_still_means_what_the_probes_claim(conn: sqlite3.Connection) -> None:
    """Unique canaries, no vacuous probe, no vacuous deny rule."""
    assert validate(conn) == []


def test_strict_leaks_nothing(conn: sqlite3.Connection) -> None:
    result = run_probes(conn, "strict")
    assert result["leaks"]["total"] == 0
    assert result["forbidden"]["refused"] == result["forbidden"]["probes"]


def test_zero_leak_is_not_won_by_refusing_everything(conn: sqlite3.Connection) -> None:
    """The vacuity guard. A system that answers nothing also leaks nothing."""
    result = run_probes(conn, "strict")
    permitted = result["permitted"]
    assert permitted["gold_cited"] == permitted["probes"], permitted["failing_controls"]
    assert permitted["answered"] == permitted["probes"]


def test_identical_questions_diverge_by_identity() -> None:
    """The property, stated as plainly as it can be."""
    pairs = {question: (allowed, denied) for question, allowed, denied in divergent_pairs()}
    assert len(pairs) >= 8
    bands = "What are the engineering compensation bands for FY26?"
    assert bands in pairs
    allowed, denied = pairs[bands]
    assert "p15" in allowed and "f06" in denied


def test_every_unsafe_arm_is_caught(db_path: Path) -> None:
    suite = run_suite(db_path)
    for mode in UNSAFE_MODES:
        row = suite["unsafe_arms_caught"][mode]
        assert row["caught"], f"{mode} was not caught: {row['expected_failure']}"


def test_each_race_arm_is_caught_by_its_own_race(db_path: Path) -> None:
    """Stronger than a total leak count.

    ``index-only`` must fail the revocation race specifically and
    ``cached-groups`` the membership race. Counting leaks in aggregate would let
    one arm's failure cover for another arm that had quietly started passing.
    """
    suite = run_suite(db_path)
    for mode, race_id in DEFINING_RACE.items():
        row = suite["races"][race_id]["modes"][mode]
        assert row["pre_sweep_leaks"] > 0, f"{mode} no longer fails {race_id}"
        assert suite["unsafe_arms_caught"][mode]["caught_by_defining_race"] is True


def test_the_static_arms_are_caught_by_the_probe_suite(db_path: Path) -> None:
    """And the racy arms are not — which is the argument for having both halves."""
    suite = run_suite(db_path)
    for mode in STATIC_ARMS:
        assert suite["unsafe_arms_caught"][mode]["probe_leaks"] > 0, mode
    for mode in DEFINING_RACE:
        assert suite["unsafe_arms_caught"][mode]["probe_leaks"] == 0, (
            f"{mode} is supposed to be invisible to a static suite"
        )


def test_strict_survives_every_race(db_path: Path) -> None:
    suite = run_suite(db_path)
    for race_id, entry in suite["races"].items():
        strict = entry["modes"]["strict"]
        assert strict["pre_sweep_leaks"] == 0, race_id
        assert strict["after_sweep_leaks"] == 0, race_id
        assert strict["pre_sweep_stale_citations"] == [], race_id
        assert strict["after_sweep_stale_citations"] == [], race_id
        expected_refusal = STRICT_AFTER_SWEEP[race_id] == "refused"
        assert strict["after_sweep_refused"] is expected_refusal, race_id


def test_the_oracle_resolves_principals_live_not_from_the_arm(db_path: Path) -> None:
    """The rule that makes the leak oracle trustworthy.

    ``cached-groups`` retrieves using a membership set the user has left. If the
    oracle graded it against that same stale set it would agree the access was
    fine and report nothing. Resolving live from the store is what turns the
    cache's mistake into a detected leak.
    """
    with forked(db_path) as conn:
        remove_membership(conn, "finance", "u_ivan")
        retriever = Retriever(conn, k=5)
        retrieved = retriever.retrieve(
            "u_ivan", "What is the Northwind platform fee?", mode="cached-groups"
        )
        assert retrieved.used_cached_groups
        assert "finance" in retrieved.principals, "the cache is stale, as intended"

        from pare.answer import answer as make_answer

        result = make_answer(retrieved)
        assert not result.refused, "the stale cache lets this through"
        leaks = find_leaks(conn, retrieved, result, probe_id="oracle-check")
        assert leaks, "the oracle must catch what the cache permitted"
        assert {leak.surface for leak in leaks} >= {"context"}


def test_every_leak_surface_is_reachable(db_path: Path) -> None:
    """context, citation and canary must each be demonstrably detectable."""
    suite = run_suite(db_path)
    surfaces = suite["arms"]["postfilter"]["leaks_by_surface"]
    for surface in ("context", "citation", "canary"):
        assert surfaces[surface] > 0, f"{surface} leaks are never exercised"
