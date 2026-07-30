"""Break each guard on purpose. A specific test must notice.

A green test suite proves nothing on its own — it might be green because the
assertions are weak. This harness removes one guard at a time and requires a
*named* test to fail. If a mutant survives, the guard it disabled was either
redundant or untested, and both are worth knowing before shipping a zero-leak
claim.

Eight mutations, covering all three of ``strict``'s guards, both halves of the
authorization policy, the chunk-ACL materialization, the answer coverage floor,
and — the meta one — the leak oracle's own rule that it must resolve principals
live rather than trust the arm under test.

    python scripts/mutation_check.py
    python scripts/mutation_check.py --list
    python scripts/mutation_check.py --only recheck

Bytecode is disabled in the child processes. An earlier version of this script
restored the source correctly and then watched Python re-import a stale ``.pyc``
compiled from the mutated text, which produced failures that survived the
restore and were impossible to reproduce by hand.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "pare"
RESULTS = REPO / "results" / "mutation_check.md"
VENV_BIN = REPO / ".venv" / "bin"


@dataclass(frozen=True)
class Mutation:
    key: str
    guard: str
    module: str
    find: str
    replace: str
    test: str
    why: str


MUTATIONS: list[Mutation] = [
    # This mutation is pointed at a *recall* test, not a leak test, and the
    # reason is the most useful thing this harness found.
    #
    # Removing the pre-filter from `strict` does NOT cause a leak: the
    # authoritative recheck runs afterwards and drops every forbidden chunk the
    # ranking let through. The first framing of this project called pre-filtering
    # and rechecking two independent security guards. The mutation check
    # disproved that — the recheck is the security guard, and pre-filtering earns
    # its place by not wasting the top-k budget on chunks the asker cannot read.
    # Aiming this mutation at a leak test would have produced a surviving mutant
    # forever; aiming it at the budget test measures what the guard actually does.
    Mutation(
        key="prefilter",
        guard="ACL filtering precedes scoring, so top-k is spent on readable chunks",
        module="retrieval.py",
        find="candidates = self._permitted_ids(principals, mode)",
        replace="candidates = list(self.bm25.chunks)",
        test="tests/test_retrieval.py::test_prefilter_scores_only_visible_chunks",
        why=(
            "scores the whole corpus, so a restricted user's top-k budget is spent "
            "on chunks the recheck will then throw away"
        ),
    ),
    Mutation(
        key="recheck",
        guard="the authoritative recheck after scoring",
        module="retrieval.py",
        find=(
            "if not authoritative_permits(self.conn, chunk.chunk_id, principals):\n"
            "                    result.dropped_by_recheck += 1\n"
            "                    continue"
        ),
        replace=(
            "if False:  # MUTANT\n"
            "                    result.dropped_by_recheck += 1\n"
            "                    continue"
        ),
        test="tests/test_freshness.py::test_revocation_window_closed_for_strict",
        why="trusts the index's ACL snapshot, reopening the revocation window",
    ),
    Mutation(
        key="staleness",
        guard="refusing to serve a superseded version",
        module="retrieval.py",
        find=(
            "if chunk.version != self.current_version.get(chunk.doc_id, chunk.version):\n"
            "                    result.dropped_stale += 1\n"
            "                    continue"
        ),
        replace=(
            "if False:  # MUTANT\n"
            "                    result.dropped_stale += 1\n"
            "                    continue"
        ),
        test=(
            "tests/test_freshness.py::"
            "test_strict_withholds_rather_than_quote_a_superseded_version"
        ),
        why="quotes whatever the index still holds after a document is revised",
    ),
    Mutation(
        key="deny-overrides",
        guard="deny beats allow",
        module="acl.py",
        find="if self.deny & principals:\n            return False",
        replace="if False:  # MUTANT\n            return False",
        test="tests/test_acl.py::test_deny_overrides_allow",
        why="unions the grants, handing the intern the compensation bands",
    ),
    Mutation(
        key="transitive-closure",
        guard="group resolution walks the whole chain",
        module="acl.py",
        find="principals.add(group_id)\n                frontier.append(group_id)",
        replace="principals.add(group_id)  # MUTANT: no recursion",
        test="tests/test_acl.py::test_resolution_is_transitive",
        why="stops after one hop, stranding anyone named only in a nested group",
    ),
    Mutation(
        key="coverage-floor",
        guard="refusing when the permitted context cannot answer",
        module="answer.py",
        find="if coverage(retrieved.question, list(window)) < COVERAGE_FLOOR:",
        replace="if False:  # MUTANT",
        test=(
            "tests/test_answer.py::"
            "test_a_withheld_paragraph_produces_a_refusal_not_an_adjacent_answer"
        ),
        why="answers the exec-only pricing question from the paragraphs around it",
    ),
    Mutation(
        key="chunk-override",
        guard="per-chunk ACLs override their document's",
        module="corpus.py",
        find="allow = doc.allow if chunk.allow is None else chunk.allow",
        replace="allow = doc.allow  # MUTANT",
        test="tests/test_acl.py::test_chunk_override_is_narrower_than_its_document",
        why="widens the exec-only appendix to everyone who can read the spec",
    ),
    Mutation(
        key="oracle-live-resolution",
        guard="the leak oracle resolves principals live, not from the arm",
        module="leaks.py",
        find="principals = resolve_principals(conn, retrieved.user_id)",
        replace="principals = retrieved.principals  # MUTANT",
        test="tests/test_adversarial.py::test_the_oracle_resolves_principals_live_not_from_the_arm",
        why="grades a stale cache against its own stale view, so it reports nothing",
    ),
]


def run(test: str) -> tuple[bool, str]:
    """Run one test node. Returns ``(passed, tail_of_output)``."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(
        [str(VENV_BIN / "pytest"), test, "-x", "-q", "--no-header"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
    )
    tail = (proc.stdout + proc.stderr).strip().splitlines()
    return proc.returncode == 0, "\n".join(tail[-3:])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()

    if args.list:
        for mutation in MUTATIONS:
            print(f"  {mutation.key:24s} {mutation.guard}")
        return 0

    selected = [
        m for m in MUTATIONS if not args.only or any(o in m.key for o in args.only)
    ]

    print("baseline: the selected tests must pass before anything is broken")
    for mutation in selected:
        passed, tail = run(mutation.test)
        if not passed:
            print(f"!! baseline failure on {mutation.test}\n{tail}")
            return 1
    print(f"baseline clean ({len(selected)} tests)\n")

    rows: list[tuple[Mutation, str, str]] = []
    for mutation in selected:
        path = SRC / mutation.module
        original = path.read_text()
        if mutation.find not in original:
            rows.append((mutation, "**ERROR**", "patch target not found in source"))
            print(f"[ERROR] {mutation.key}: patch target missing")
            continue

        path.write_text(original.replace(mutation.find, mutation.replace, 1))
        try:
            passed, tail = run(mutation.test)
        finally:
            path.write_text(original)

        if passed:
            rows.append((mutation, "**NO — GAP**", "the mutant survived: guard is not covered"))
            print(f"[GAP]    {mutation.key}: mutant survived {mutation.test}")
        else:
            rows.append((mutation, "caught", tail.splitlines()[-1] if tail else ""))
            print(f"[caught] {mutation.key}")

    print("\nverifying the source was restored")
    restored_ok, tail = run("tests/")
    if not restored_ok:
        print(f"!! the suite does not pass after restore\n{tail}")

    caught = sum(1 for _, verdict, _ in rows if verdict == "caught")
    lines = [
        "# Mutation check",
        "",
        "Each row disables one guard and names the test that must fail. A surviving",
        "mutant means the guard is redundant or untested — either way the zero-leak",
        "claim rests on less than it appears to.",
        "",
        f"**{caught}/{len(rows)} mutants caught.**",
        "",
        "| guard | mutation | test that must fail | caught |",
        "|---|---|---|---|",
    ]
    for mutation, verdict, _ in rows:
        lines.append(
            f"| {mutation.guard} | {mutation.why} | `{mutation.test.split('::')[-1]}` "
            f"| {verdict} |"
        )
    lines += ["", f"Source restored and full suite passing: {'yes' if restored_ok else 'NO'}", ""]
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text("\n".join(lines))
    print(f"\nwrote {RESULTS.relative_to(REPO)}  ({caught}/{len(rows)} caught)")

    if caught != len(rows) or not restored_ok:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
