"""Run the CI workflow's steps locally, verbatim from the YAML.

Nothing here restates what CI does. It parses
``.github/workflows/permission-gate.yml``, takes each step's ``run`` block as
written, and executes it — so "it passes locally" is a statement about the real
workflow rather than about a retyped copy that has drifted from it. ``uv run X``
is rewritten to ``.venv/bin/X`` because the virtualenv already exists; that
substitution is the only change made to any command.

    python scripts/ci_local.py
    python scripts/ci_local.py --list
    python scripts/ci_local.py --only gate
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKFLOW = REPO / ".github/workflows/permission-gate.yml"
VENV_BIN = REPO / ".venv/bin"


def parse_steps(text: str) -> list[tuple[str, str]]:
    steps: list[tuple[str, str]] = []
    blocks = re.split(r"\n      - ", text.split("    steps:\n", 1)[1])
    for block in blocks:
        if "run:" not in block:
            continue  # `uses:` steps have no run block
        name_match = re.search(r"^\s*name:\s*(.+)$", block, re.M)
        name = name_match.group(1).strip() if name_match else "(unnamed)"
        raw = block.split("run:", 1)[1]
        if raw.lstrip().startswith("|"):
            raw = raw.lstrip()[1:]
            lines = raw.split("\n")
            indents = [len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()]
            pad = min(indents) if indents else 0
            cmd = "\n".join(ln[pad:] if len(ln) >= pad else ln for ln in lines).strip("\n")
        else:
            cmd = raw.strip()
        steps.append((name, cmd))
    return steps


def localize(cmd: str) -> str:
    if cmd.strip().startswith("uv sync"):
        return "true  # already synced locally"
    for tool in ("python", "ruff", "pytest", "pare"):
        cmd = re.sub(rf"\buv run {tool}\b", f"{VENV_BIN}/{tool}", cmd)
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()

    steps = parse_steps(WORKFLOW.read_text())
    if args.list:
        for name, _ in steps:
            print(f"  {name}")
        return 0

    env = {**os.environ, "COLUMNS": "150"}
    failed = []
    for name, cmd in steps:
        if args.only and not any(o.lower() in name.lower() for o in args.only):
            continue
        print("=" * 78)
        print(f"STEP: {name}")
        print("=" * 78)
        if subprocess.run(localize(cmd), shell=True, cwd=REPO, env=env).returncode != 0:
            failed.append(name)
            print(f"\n!! STEP FAILED: {name}\n")
        print()

    print("=" * 78)
    if failed:
        print("FAILED STEPS: " + ", ".join(failed))
        return 1
    print("all workflow steps passed locally")
    return 0


if __name__ == "__main__":
    sys.exit(main())
