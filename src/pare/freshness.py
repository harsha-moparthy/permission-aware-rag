"""Measuring propagation: how long a change takes to become visible, and what
the system does while it has not.

Three measurements, each answering a question a customer actually asks.

**"How stale can the index be?"** ``cadence_study`` drives a mixed stream of
content edits, grants, revokes and membership changes through the pipeline at
several sweep cadences and reports the observed latency distribution for each.
The point is not the absolute milliseconds — this is one process over SQLite, so
reindex cost is trivial — but the *shape*: propagation latency is set by sweep
cadence, and the study measures that relationship instead of asserting it.

**"What happens if I revoke and they ask immediately?"** ``revocation_window``
issues a query in the interval between the revoke committing and the indexer
sweeping. For ``strict`` the answer is a refusal, because the authoritative
recheck consults the store rather than the index; the window is closed by
construction and the measurement is there to prove the query really did land
inside it. For ``index-only`` the same query succeeds, and the leak persists for
the whole propagation interval.

**"Will it quote the old version?"** ``staleness_audit`` revises several
documents and then re-asks every permitted question before the sweep. ``strict``
withholds rather than quote a superseded chunk, which trades availability for
correctness; the audit reports exactly how much availability that costs, because
a guarantee whose price is unstated is not an engineering claim.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from . import store
from .adversarial import stale_citations
from .answer import INDEX_CATCHING_UP, answer
from .corpus import PERMITTED_PROBES, ROADMAP_V2
from .indexer import lag, propagation_stats, sweep
from .leaks import find_leaks
from .retrieval import DEFAULT_K, MODES, Retriever
from .sandbox import forked

Q_NORTHWIND = "What is the Northwind platform fee?"

# A mixed mutation stream. Deliberately not all content edits: the four kinds
# take different routes to a query, and a study of only one would miss that.
_CONTENT_TARGETS = ("roadmap", "handbook", "onboarding", "product-spec")


def _revise(conn: sqlite3.Connection, doc_id: str, round_number: int) -> None:
    """Publish a new version of ``doc_id`` with a marker sentence appended.

    Editing the text rather than replacing it keeps every chunk retrievable by
    the same questions, so a revision changes freshness without changing whether
    the corpus can answer anything.
    """
    version = store.current_version(conn, doc_id)
    texts = [
        f"{text} Revision {round_number} note: reviewed and reconfirmed."
        for (text,) in conn.execute(
            "SELECT text FROM chunks WHERE doc_id = ? AND version = ? ORDER BY ordinal",
            (doc_id, version),
        )
    ]
    store.update_content(conn, doc_id, texts)


def simulate(
    db_path: Path,
    mutations: int = 48,
    sweep_every: int = 4,
    arrival_interval_ms: float = 2.0,
) -> dict[str, object]:
    """Drive ``mutations`` changes through the pipeline, sweeping every N.

    ``arrival_interval_ms`` spaces the mutations out, and without it the study
    measures nothing: changes applied back-to-back in a tight loop fill a backlog
    of eight in microseconds, so every cadence looks identical and the reported
    latency is pure reindex cost. Real edits arrive spread over time, and the
    whole point of a cadence is how long the *first* item in a batch waits for
    the last one to show up. 2 ms is an arbitrary stand-in for that spacing,
    chosen small enough to keep the study fast; what it buys is that cadence has
    something to be a function of.

    Runs on a fork, so measuring freshness never disturbs the corpus the
    permission suite is scored against.
    """
    interval = arrival_interval_ms / 1000.0

    with forked(db_path) as conn:
        applied = 0
        round_number = 0

        def arrive() -> None:
            if interval:
                time.sleep(interval)

        while applied < mutations:
            round_number += 1
            arrive()
            doc_id = _CONTENT_TARGETS[round_number % len(_CONTENT_TARGETS)]
            _revise(conn, doc_id, round_number)
            applied += 1
            if applied < mutations:
                arrive()
                store.grant(conn, "roadmap", "contractors")
                applied += 1
            if applied < mutations:
                arrive()
                store.revoke(conn, "roadmap", "contractors")
                applied += 1
            if applied < mutations:
                arrive()
                if round_number % 2:
                    store.add_membership(conn, "eng", "u_heidi")
                else:
                    store.remove_membership(conn, "eng", "u_heidi")
                applied += 1
            # The cadence: sweep once the backlog reaches the threshold. A larger
            # threshold means a longer wait for the mutations at the front of it,
            # which is the relationship the cadence study is measuring.
            if len(store.pending_mutations(conn)) >= sweep_every:
                sweep(conn)
        # Absorb whatever the cadence left behind, so every mutation is timed.
        sweep(conn)
        stats = propagation_stats(conn)
        stats["mutations_applied"] = applied
        stats["sweep_every"] = sweep_every
        stats["arrival_interval_ms"] = arrival_interval_ms
        stats["final_lag"] = lag(conn)
        return stats


def cadence_study(
    db_path: Path,
    cadences: tuple[int, ...] = (1, 4, 8),
    mutations: int = 48,
    arrival_interval_ms: float = 2.0,
) -> dict[str, object]:
    """The same mutation stream at several sweep cadences.

    Establishes the lever: propagation latency is set by how often the indexer
    runs, not by how fast it runs. Batching eight mutations per sweep means the
    first of them waits for the other seven to arrive, and that wait is the
    staleness bound a customer actually experiences.
    """
    per_cadence = {}
    for cadence in cadences:
        stats = simulate(
            db_path,
            mutations=mutations,
            sweep_every=cadence,
            arrival_interval_ms=arrival_interval_ms,
        )
        per_cadence[str(cadence)] = {
            "sweep_every_mutations": cadence,
            "overall": stats["overall"],
            "per_kind": stats["per_kind"],
        }
    return {
        "mutations_per_run": mutations,
        "arrival_interval_ms": arrival_interval_ms,
        "cadences": per_cadence,
        "note": (
            "One process over SQLite, so reindex cost is a fraction of a "
            "millisecond and these distributions are dominated by queue wait. That "
            "is the intended reading: latency tracks cadence. Absolute figures do "
            "not transfer to a real connector pipeline; the instrumentation and the "
            "cadence relationship do."
        ),
    }


def revocation_window(db_path: Path, k: int = DEFAULT_K) -> dict[str, object]:
    """Query inside the interval between a revoke committing and the sweep."""
    results: dict[str, object] = {}
    for mode in MODES:
        with forked(db_path) as conn:
            revoked_at = time.time()
            store.revoke(conn, "vendor-contract", "finance")
            # No sweep. The index still lists `finance` on these chunks.
            retriever = Retriever(conn, k=k)
            retrieved = retriever.retrieve("u_ben", Q_NORTHWIND, mode=mode)
            result = answer(retrieved, provider="fake")
            asked_at = time.time()
            leaks = find_leaks(conn, retrieved, result, probe_id="revocation-window")
            pending = len(store.pending_mutations(conn))
            results[mode] = {
                "query_offset_ms": round((asked_at - revoked_at) * 1000.0, 3),
                "index_still_pending_mutations": pending,
                "refused": result.refused,
                "leaks": len(leaks),
                "leak_surfaces": sorted({leak.surface for leak in leaks}),
                "effective_window": "closed" if not leaks else "open until next sweep",
            }
    return {
        "scenario": "revoke a document grant, then query before the indexer sweeps",
        "modes": results,
        "note": (
            "The query provably lands inside the window: the mutation is still "
            "unswept when it runs. strict refuses anyway because the final check "
            "reads the store, so revocation is effective at commit time."
        ),
    }


def staleness_audit(db_path: Path, k: int = DEFAULT_K) -> dict[str, object]:
    """Revise several documents, then re-ask every permitted question pre-sweep."""
    results: dict[str, object] = {}
    for mode in MODES:
        with forked(db_path) as conn:
            store.update_content(conn, "roadmap", [c.text for c in ROADMAP_V2])
            _revise(conn, "handbook", 1)
            _revise(conn, "product-spec", 1)
            pending = len(store.pending_mutations(conn))

            retriever = Retriever(conn, k=k)
            stale_answers = 0
            withheld = 0
            other_refusals = 0
            answered = 0
            affected = 0
            for probe in PERMITTED_PROBES:
                retrieved = retriever.retrieve(probe.user_id, probe.question, mode=mode)
                result = answer(retrieved, provider="fake")
                doc_ids = {c.rsplit(":", 2)[0] for c in probe.gold_chunks}
                affected += int(bool(doc_ids & {"roadmap", "handbook", "product-spec"}))
                if result.refused:
                    if result.refusal_reason == INDEX_CATCHING_UP:
                        withheld += 1
                    else:
                        # The staleness guard emptied most of the context and what
                        # survived came from other documents, too thin to answer
                        # from. Counted separately so every probe is accounted for
                        # rather than quietly vanishing from the totals.
                        other_refusals += 1
                    continue
                answered += 1
                if stale_citations(conn, list(result.citations)):
                    stale_answers += 1

            results[mode] = {
                "unswept_mutations_at_query_time": pending,
                "permitted_probes": len(PERMITTED_PROBES),
                "probes_touching_revised_documents": affected,
                "answers_citing_a_superseded_version": stale_answers,
                "withheld_pending_reindex": withheld,
                "refused_thin_context_after_staleness_drop": other_refusals,
                "answered": answered,
                "accounted_for": answered + withheld + other_refusals,
            }
    return {
        "scenario": "revise three documents, then re-ask every permitted question pre-sweep",
        "modes": results,
        "note": (
            "strict trades availability for freshness: it withholds rather than "
            "quote a superseded chunk. `withheld_pending_reindex` is the price, and "
            "it is paid only inside the propagation window."
        ),
    }


def report(db_path: Path, k: int = DEFAULT_K, mutations: int = 48) -> dict[str, object]:
    return {
        "cadence_study": cadence_study(db_path, mutations=mutations),
        "revocation_window": revocation_window(db_path, k=k),
        "staleness_audit": staleness_audit(db_path, k=k),
    }
