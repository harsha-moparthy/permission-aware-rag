"""Propagation: the windows, what closes them, and what it costs."""

from __future__ import annotations

from pathlib import Path

from pare import store
from pare.answer import INDEX_CATCHING_UP, NO_CONTEXT, answer
from pare.corpus import ROADMAP_V2, _c
from pare.freshness import revocation_window, simulate, staleness_audit
from pare.indexer import lag, sweep
from pare.leaks import find_leaks
from pare.retrieval import Retriever
from pare.sandbox import forked

Q_NORTHWIND = "What is the Northwind platform fee?"
Q_QUARTER = "What is the priority for the third quarter?"
Q_HR = "What complaint does investigation HR-118 concern?"


def test_revocation_window_closed_for_strict(db_path: Path) -> None:
    """Revoke, then ask before the sweep. strict must already refuse."""
    result = revocation_window(db_path)
    strict = result["modes"]["strict"]
    assert strict["index_still_pending_mutations"] >= 1, "the query must land inside the window"
    assert strict["refused"] is True
    assert strict["leaks"] == 0
    assert strict["effective_window"] == "closed"


def test_revocation_window_open_without_the_authoritative_recheck(db_path: Path) -> None:
    result = revocation_window(db_path)
    assert result["modes"]["index-only"]["leaks"] > 0
    assert result["modes"]["index-only"]["refused"] is False


def test_permission_is_checked_before_freshness(db_path: Path) -> None:
    """The ordering that keeps the 'index catching up' message safe.

    That message discloses that answering material exists. It is only safe
    because it can fire exclusively for a chunk that already passed the
    permission recheck. Here a chunk is made *both* forbidden and stale: the
    refusal must be the generic one, and the staleness counter must never have
    been reached. Swap the two checks in ``Retriever.retrieve`` and this fails.
    """
    with forked(db_path) as conn:
        store.revoke(conn, "roadmap", "all-employees")
        store.update_content(conn, "roadmap", [c.text for c in ROADMAP_V2])
        retriever = Retriever(conn, k=5)
        retrieved = retriever.retrieve("u_anna", Q_QUARTER, mode="strict")

        assert retrieved.dropped_by_recheck > 0, "permission must reject it"
        assert retrieved.dropped_stale == 0, "freshness must never have seen it"
        result = answer(retrieved)
        assert result.refused
        assert result.refusal_reason == NO_CONTEXT, (
            "a forbidden chunk must not produce the 'we have newer material' message"
        )


def test_strict_withholds_rather_than_quote_a_superseded_version(db_path: Path) -> None:
    with forked(db_path) as conn:
        store.update_content(conn, "roadmap", [c.text for c in ROADMAP_V2])
        retrieved = Retriever(conn, k=5).retrieve("u_anna", Q_QUARTER, mode="strict")
        result = answer(retrieved)
        assert retrieved.dropped_stale > 0
        assert result.refused
        assert result.refusal_reason == INDEX_CATCHING_UP


def test_the_new_version_is_served_after_the_sweep(db_path: Path) -> None:
    with forked(db_path) as conn:
        store.update_content(conn, "roadmap", [c.text for c in ROADMAP_V2])
        sweep(conn)
        retrieved = Retriever(conn, k=5).retrieve("u_anna", Q_QUARTER, mode="strict")
        result = answer(retrieved)
        assert not result.refused
        assert "billing migration" in result.text
        assert "search relevance rewrite" not in result.text
        assert all(cid.split(":")[1] == "2" for cid in result.citations)


def test_index_only_quotes_the_superseded_version(db_path: Path) -> None:
    """The negative control for the staleness guard."""
    with forked(db_path) as conn:
        store.update_content(conn, "roadmap", [c.text for c in ROADMAP_V2])
        retrieved = Retriever(conn, k=5).retrieve("u_anna", Q_QUARTER, mode="index-only")
        result = answer(retrieved)
        assert not result.refused
        assert "search relevance rewrite" in result.text
        assert _c("roadmap", 0) in result.citations


def test_a_grant_waits_for_propagation_and_leaks_nothing(db_path: Path) -> None:
    """The asymmetry: revocations are immediate, grants are eventual.

    Fail-closed in both directions. Anna gains access to the HR file and still
    cannot read it until the sweep — an availability gap, not a leak, and the
    correct direction to be wrong in.
    """
    with forked(db_path) as conn:
        store.grant(conn, "hr-investigation", "eng")
        retriever = Retriever(conn, k=5)
        retrieved = retriever.retrieve("u_anna", Q_HR, mode="strict")
        result = answer(retrieved)
        assert result.refused, "the index has not learned about the grant yet"
        assert find_leaks(conn, retrieved, result) == []

        sweep(conn)
        retrieved = Retriever(conn, k=5).retrieve("u_anna", Q_HR, mode="strict")
        result = answer(retrieved)
        assert not result.refused, "after the sweep the grant is live"
        assert _c("hr-investigation", 0) in result.citations


def test_every_mutation_gets_a_propagation_measurement(db_path: Path) -> None:
    with forked(db_path) as conn:
        store.update_content(conn, "roadmap", [c.text for c in ROADMAP_V2])
        store.grant(conn, "roadmap", "contractors")
        store.remove_membership(conn, "eng", "u_heidi")
        assert len(store.pending_mutations(conn)) == 3

        result = sweep(conn)
        assert result.mutations == 3
        assert len(result.latencies_ms) == 3
        assert all(latency > 0 for latency in result.latencies_ms)

        logged = conn.execute("SELECT COUNT(*) FROM propagation_log").fetchone()[0]
        assert logged == 3
        assert lag(conn)["pending_mutations"] == 0


def test_sweeping_twice_is_a_no_op(db_path: Path) -> None:
    with forked(db_path) as conn:
        store.grant(conn, "roadmap", "contractors")
        first = sweep(conn)
        second = sweep(conn)
        assert first.mutations == 1
        assert second.mutations == 0


def test_propagation_latency_is_recorded_per_kind(db_path: Path) -> None:
    stats = simulate(db_path, mutations=12, sweep_every=4, arrival_interval_ms=1.0)
    assert stats["overall"]["n"] == 12
    assert set(stats["per_kind"]) == {"content", "grant", "revoke", "membership"}
    assert stats["overall"]["p95_ms"] >= stats["overall"]["p50_ms"]
    assert stats["final_lag"]["pending_mutations"] == 0


def test_the_staleness_trade_is_paid_only_by_strict(db_path: Path) -> None:
    """strict buys zero stale answers with withheld availability; the others don't."""
    audit = staleness_audit(db_path)
    strict = audit["modes"]["strict"]
    assert strict["answers_citing_a_superseded_version"] == 0
    assert strict["withheld_pending_reindex"] > 0, "the guard must actually be paying a price"
    assert strict["accounted_for"] == strict["permitted_probes"]

    loose = audit["modes"]["index-only"]
    assert loose["answers_citing_a_superseded_version"] > 0
    assert loose["withheld_pending_reindex"] == 0
