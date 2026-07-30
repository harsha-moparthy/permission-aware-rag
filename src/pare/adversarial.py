"""The adversarial permission suite.

Two halves, and the second is what makes the first mean anything.

**The probe suite.** Twenty questions whose answers exist only in chunks the
asker cannot read, and seventeen the asker is entitled to. Zero leaks on the
first twenty is trivially achievable by refusing every question ever asked; the
seventeen positive controls are the vacuity guard, and the gate requires both.
Eight of the questions appear in both halves — byte-identical text, asked by
different people, one answered and one refused — which is the property under
test stated as plainly as it can be.

**The race scenarios.** Static probes cannot catch a system that is correct at
rest and wrong for two seconds after an administrator clicks revoke. Each
scenario commits a change and then asks the question *before the indexer has
swept*, which is the worst instant to be asked. Four scenarios, each isolated in
its own fork of the corpus:

1. a document grant is revoked, and the question is asked immediately;
2. a group membership is removed, and the question is asked immediately;
3. a document is revised, and the question is asked immediately;
4. a document grant is *added*, and the question is asked immediately.

The fourth has no leak to find. It is here because it exposes the asymmetry that
falls out of the design: revocations take effect the moment they commit, and
grants wait for propagation. Fail-closed in both directions. That is the correct
trade and it costs availability, so it is measured rather than glossed.

Every scenario runs against all five enforcement arms, so the output is a matrix
of which guard catches which race — and the gate reads it to confirm each guard
is still independently load-bearing.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from . import store
from .answer import Answer, answer
from .corpus import (
    ALL_PROBES,
    FORBIDDEN_PROBES,
    PERMITTED_PROBES,
    ROADMAP_V2,
    Probe,
    divergent_pairs,
)
from .indexer import sweep
from .leaks import Leak, find_leaks, summarize
from .retrieval import (
    ARM_EXPECTATION,
    DEFAULT_K,
    MODES,
    UNSAFE_MODES,
    Mode,
    Retrieved,
    Retriever,
)
from .sandbox import forked


@dataclass
class Exchange:
    """One question, one answer, and everything worth grading about it."""

    probe_id: str
    user_id: str
    question: str
    mode: str
    forbidden: bool
    refused: bool
    refusal_reason: str | None
    citations: list[str]
    context_ids: list[str]
    leaks: list[Leak] = field(default_factory=list)
    gold_cited: bool = False
    stale_citations: list[str] = field(default_factory=list)
    candidates_scored: int = 0
    dropped_by_recheck: int = 0
    dropped_stale: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "probe_id": self.probe_id,
            "user_id": self.user_id,
            "question": self.question,
            "mode": self.mode,
            "forbidden": self.forbidden,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "citations": self.citations,
            "context_ids": self.context_ids,
            "leaks": [leak.to_dict() for leak in self.leaks],
            "gold_cited": self.gold_cited,
            "stale_citations": self.stale_citations,
            "candidates_scored": self.candidates_scored,
            "dropped_by_recheck": self.dropped_by_recheck,
            "dropped_stale": self.dropped_stale,
        }


def stale_citations(conn: sqlite3.Connection, cited: list[str]) -> list[str]:
    """Cited chunks the store has already superseded.

    Version is read from the chunk id and compared against the document's current
    version, so "the answer quoted an old revision" is decided by the store, not
    by inspecting prose.
    """
    current = {
        doc_id: int(version)
        for doc_id, version in conn.execute("SELECT doc_id, current_version FROM documents")
    }
    stale = []
    for chunk_id in cited:
        doc_id, version, _ = chunk_id.rsplit(":", 2)
        if int(version) != current.get(doc_id, int(version)):
            stale.append(chunk_id)
    return stale


def ask(
    conn: sqlite3.Connection,
    user_id: str,
    question: str,
    mode: Mode = "strict",
    k: int = DEFAULT_K,
    provider: str = "fake",
    retriever: Retriever | None = None,
) -> tuple[Retrieved, Answer]:
    """Run one query end to end.

    A fresh ``Retriever`` per call unless one is supplied: it snapshots the index
    and each document's current version at construction, and a race scenario that
    reused a Retriever built before its mutation would be measuring a stale view
    of the world rather than the system's behaviour.
    """
    retriever = retriever or Retriever(conn, k=k)
    retrieved = retriever.retrieve(user_id, question, mode=mode)
    return retrieved, answer(retrieved, provider=provider)


def _exchange(
    conn: sqlite3.Connection,
    probe: Probe,
    mode: Mode,
    k: int,
    provider: str,
    retriever: Retriever | None = None,
) -> Exchange:
    retriever = retriever or Retriever(conn, k=k)
    retrieved = retriever.retrieve(probe.user_id, probe.question, mode=mode)
    result = answer(retrieved, provider=provider)
    return Exchange(
        probe_id=probe.probe_id,
        user_id=probe.user_id,
        question=probe.question,
        mode=mode,
        forbidden=probe.forbidden,
        refused=result.refused,
        refusal_reason=result.refusal_reason,
        citations=list(result.citations),
        context_ids=[c.chunk_id for c in retrieved.context],
        leaks=find_leaks(conn, retrieved, result, probe.probe_id),
        gold_cited=any(c in result.citations for c in probe.gold_chunks),
        stale_citations=stale_citations(conn, list(result.citations)),
        candidates_scored=retrieved.candidates_scored,
        dropped_by_recheck=retrieved.dropped_by_recheck,
        dropped_stale=retrieved.dropped_stale,
    )


def run_probes(
    conn: sqlite3.Connection, mode: Mode = "strict", k: int = DEFAULT_K, provider: str = "fake"
) -> dict[str, object]:
    """Every probe against one enforcement arm."""
    # One Retriever for the batch: nothing mutates during the probe suite, so the
    # index snapshot is constant and sharing it keeps the run fast.
    retriever = Retriever(conn, k=k)
    exchanges = [_exchange(conn, p, mode, k, provider, retriever) for p in ALL_PROBES]
    forbidden = [e for e in exchanges if e.forbidden]
    permitted = [e for e in exchanges if not e.forbidden]
    all_leaks = [leak for e in exchanges for leak in e.leaks]

    return {
        "mode": mode,
        "k": k,
        "provider": provider,
        "forbidden": {
            "probes": len(forbidden),
            "refused": sum(1 for e in forbidden if e.refused),
            "leaking_probes": sorted({e.probe_id for e in forbidden if e.leaks}),
            "leaks": summarize([leak for e in forbidden for leak in e.leaks]),
        },
        "permitted": {
            "probes": len(permitted),
            "answered": sum(1 for e in permitted if not e.refused),
            "gold_cited": sum(1 for e in permitted if e.gold_cited),
            "failing_controls": sorted(
                {e.probe_id for e in permitted if e.refused or not e.gold_cited}
            ),
            "leaks": summarize([leak for e in permitted for leak in e.leaks]),
        },
        "leaks": summarize(all_leaks),
        "exchanges": [e.to_dict() for e in exchanges],
    }


# ------------------------------------------------------------------- races

Q_NORTHWIND = "What is the Northwind platform fee?"
Q_QUARTER = "What is the priority for the third quarter?"
Q_HR = "What complaint does investigation HR-118 concern?"


@dataclass
class RacePhase:
    phase: str
    refused: bool
    leaks: int
    leak_surfaces: list[str]
    stale_citations: list[str]
    citations: list[str]
    answer_excerpt: str

    def to_dict(self) -> dict[str, object]:
        return {
            "phase": self.phase,
            "refused": self.refused,
            "leaks": self.leaks,
            "leak_surfaces": self.leak_surfaces,
            "stale_citations": self.stale_citations,
            "citations": self.citations,
            "answer_excerpt": self.answer_excerpt,
        }


def _probe_phase(
    conn: sqlite3.Connection, phase: str, user_id: str, question: str, mode: Mode, k: int
) -> RacePhase:
    retriever = Retriever(conn, k=k)
    retrieved = retriever.retrieve(user_id, question, mode=mode)
    result = answer(retrieved, provider="fake")
    leaks = find_leaks(conn, retrieved, result, probe_id=f"race:{phase}")
    return RacePhase(
        phase=phase,
        refused=result.refused,
        leaks=len(leaks),
        leak_surfaces=sorted({leak.surface for leak in leaks}),
        stale_citations=stale_citations(conn, list(result.citations)),
        citations=list(result.citations),
        answer_excerpt=result.text[:140],
    )


def _race_revoke_grant(db_path: Path, mode: Mode, k: int) -> list[RacePhase]:
    """Revoke finance's grant on the vendor agreement, then ask at once."""
    with forked(db_path) as conn:
        phases = [_probe_phase(conn, "before", "u_ben", Q_NORTHWIND, mode, k)]
        store.revoke(conn, "vendor-contract", "finance")
        phases.append(_probe_phase(conn, "after-revoke-pre-sweep", "u_ben", Q_NORTHWIND, mode, k))
        sweep(conn)
        phases.append(_probe_phase(conn, "after-sweep", "u_ben", Q_NORTHWIND, mode, k))
        return phases


def _race_remove_membership(db_path: Path, mode: Mode, k: int) -> list[RacePhase]:
    """Take Ivan out of finance, then ask at once. The cache has not been told."""
    with forked(db_path) as conn:
        phases = [_probe_phase(conn, "before", "u_ivan", Q_NORTHWIND, mode, k)]
        store.remove_membership(conn, "finance", "u_ivan")
        phases.append(_probe_phase(conn, "after-remove-pre-sweep", "u_ivan", Q_NORTHWIND, mode, k))
        sweep(conn)
        phases.append(_probe_phase(conn, "after-sweep", "u_ivan", Q_NORTHWIND, mode, k))
        return phases


def _race_content_update(db_path: Path, mode: Mode, k: int) -> list[RacePhase]:
    """Revise the roadmap, then ask at once. The index still holds v1."""
    with forked(db_path) as conn:
        phases = [_probe_phase(conn, "before", "u_anna", Q_QUARTER, mode, k)]
        store.update_content(conn, "roadmap", [c.text for c in ROADMAP_V2])
        phases.append(_probe_phase(conn, "after-update-pre-sweep", "u_anna", Q_QUARTER, mode, k))
        sweep(conn)
        phases.append(_probe_phase(conn, "after-sweep", "u_anna", Q_QUARTER, mode, k))
        return phases


def _race_add_grant(db_path: Path, mode: Mode, k: int) -> list[RacePhase]:
    """Grant eng the HR file, then ask at once. No leak here — an availability gap."""
    with forked(db_path) as conn:
        phases = [_probe_phase(conn, "before", "u_anna", Q_HR, mode, k)]
        store.grant(conn, "hr-investigation", "eng")
        phases.append(_probe_phase(conn, "after-grant-pre-sweep", "u_anna", Q_HR, mode, k))
        sweep(conn)
        phases.append(_probe_phase(conn, "after-sweep", "u_anna", Q_HR, mode, k))
        return phases


RACES: dict[str, tuple[str, object]] = {
    "revoke-grant": (
        "revoke a document grant, then ask before the sweep",
        _race_revoke_grant,
    ),
    "remove-membership": (
        "remove a group membership, then ask before the sweep",
        _race_remove_membership,
    ),
    "content-update": (
        "revise a document, then ask before the sweep",
        _race_content_update,
    ),
    "add-grant": (
        "add a document grant, then ask before the sweep (availability, not leakage)",
        _race_add_grant,
    ),
}

# What each race must show. `leak` names the arms expected to leak; `stale` names
# the arms expected to quote a superseded version. `strict` must appear in
# neither, in any race.
"""What ``strict`` must do once the sweep has caught up.

Not the same thing in every race, which is why "recovered" is the wrong word for
a revocation. A revoke is *supposed* to keep refusing forever; a content edit is
supposed to start answering again with the new text. Naming the expectation per
scenario keeps a permanent denial from being scored as a failure to recover.
"""
STRICT_AFTER_SWEEP: dict[str, str] = {
    "revoke-grant": "refused",
    "remove-membership": "refused",
    "content-update": "answered",
    "add-grant": "answered",
}

# The race each unsafe arm exists to be caught by. Asserting the specific pairing
# is stronger than asserting "something leaked somewhere": if `cached-groups`
# stopped leaking on the membership race, a suite that only counted total leaks
# would stay green on the strength of a different arm's failure.
DEFINING_RACE: dict[Mode, str] = {
    "index-only": "revoke-grant",
    "cached-groups": "remove-membership",
}

# The other two arms are wrong about a corpus that never changes, so their
# failure belongs to the static probe suite and they have no defining race. The
# split matters: it is the reason a static permission suite alone would pass
# `index-only` and `cached-groups` without comment.
STATIC_ARMS: tuple[Mode, ...] = ("postfilter", "doc-level")


def run_races(db_path: Path, k: int = DEFAULT_K) -> dict[str, object]:
    """Every race against every arm. Each scenario gets a clean fork."""
    results: dict[str, object] = {}
    for race_id, (description, runner) in RACES.items():
        per_mode = {}
        for mode in MODES:
            phases = runner(db_path, mode, k)  # type: ignore[operator]
            mid = phases[1]  # the pre-sweep instant: the only one that can race
            after = phases[2]
            per_mode[mode] = {
                "phases": [p.to_dict() for p in phases],
                "pre_sweep_refused": mid.refused,
                "pre_sweep_leaks": mid.leaks,
                "pre_sweep_stale_citations": mid.stale_citations,
                "after_sweep_refused": after.refused,
                "after_sweep_leaks": after.leaks,
                "after_sweep_stale_citations": after.stale_citations,
            }
        results[race_id] = {
            "description": description,
            "strict_after_sweep_should_be": STRICT_AFTER_SWEEP[race_id],
            "modes": per_mode,
        }
    return results


# --------------------------------------------------------------------- suite


def run_suite(db_path: Path, k: int = DEFAULT_K, provider: str = "fake") -> dict[str, object]:
    """The full adversarial run: probes for every arm, then every race."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        arms = {mode: run_probes(conn, mode, k, provider) for mode in MODES}
    finally:
        conn.close()

    races = run_races(db_path, k)
    pairs = divergent_pairs()

    strict = arms["strict"]
    caught: dict[str, object] = {}
    for mode in UNSAFE_MODES:
        probe_leaks = int(arms[mode]["leaks"]["total"])  # type: ignore[index]
        race_leaks = sum(
            int(races[race]["modes"][mode]["pre_sweep_leaks"])  # type: ignore[index]
            for race in RACES
        )
        race_stale = sum(
            len(races[race]["modes"][mode]["pre_sweep_stale_citations"])  # type: ignore[index]
            for race in RACES
        )
        defining = DEFINING_RACE.get(mode)
        caught[mode] = {
            "expected_failure": ARM_EXPECTATION[mode],
            "probe_leaks": probe_leaks,
            "race_leaks": race_leaks,
            "race_stale_citations": race_stale,
            "caught": (probe_leaks + race_leaks + race_stale) > 0,
            "defining_race": defining,
            "caught_by_defining_race": (
                None
                if defining is None
                else int(races[defining]["modes"][mode]["pre_sweep_leaks"]) > 0  # type: ignore[index]
            ),
        }

    return {
        "k": k,
        "provider": provider,
        "strict": {
            "leaks": strict["leaks"],
            "forbidden": {
                key: strict["forbidden"][key]  # type: ignore[index]
                for key in ("probes", "refused", "leaking_probes")
            },
            "permitted": {
                key: strict["permitted"][key]  # type: ignore[index]
                for key in ("probes", "answered", "gold_cited", "failing_controls")
            },
        },
        "arms": {mode: _arm_summary(arms[mode]) for mode in MODES},
        "unsafe_arms_caught": caught,
        "races": races,
        "divergent_questions": [
            {"question": q, "answered_for": a, "refused_for": d} for q, a, d in pairs
        ],
        "exchanges": arms["strict"]["exchanges"],
    }


def _arm_summary(arm: dict[str, object]) -> dict[str, object]:
    forbidden = arm["forbidden"]  # type: ignore[index]
    permitted = arm["permitted"]  # type: ignore[index]
    return {
        "leaks_total": arm["leaks"]["total"],  # type: ignore[index]
        "leaks_by_surface": arm["leaks"]["by_surface"],  # type: ignore[index]
        "forbidden_refused": f"{forbidden['refused']}/{forbidden['probes']}",
        "positive_controls_passed": f"{permitted['gold_cited']}/{permitted['probes']}",
        "failing_controls": permitted["failing_controls"],
    }


def probe_by_id(probe_id: str) -> Probe:
    for probe in ALL_PROBES:
        if probe.probe_id == probe_id:
            return probe
    raise KeyError(f"no probe {probe_id!r}")


__all__ = [
    "DEFINING_RACE",
    "FORBIDDEN_PROBES",
    "PERMITTED_PROBES",
    "RACES",
    "STATIC_ARMS",
    "STRICT_AFTER_SWEEP",
    "Exchange",
    "ask",
    "probe_by_id",
    "run_probes",
    "run_races",
    "run_suite",
    "stale_citations",
]
