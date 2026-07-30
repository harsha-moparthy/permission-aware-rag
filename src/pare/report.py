"""Assembles ``results/report.json`` — the single artifact everything else cites.

The README quotes no number that is not in here, and CI gates on this file rather
than on console output. That is the point: a claim in prose is an opinion, a
claim keyed to a regenerable artifact is evidence.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from . import freshness, quality
from .adversarial import run_suite
from .corpus import validate
from .retrieval import DEFAULT_K


def corpus_facts(db_path: Path) -> dict[str, Any]:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "documents": one("SELECT COUNT(*) FROM documents"),
            "chunks": one("SELECT COUNT(*) FROM chunks"),
            "indexed_chunks": one("SELECT COUNT(*) FROM idx_chunks"),
            "canaries": one("SELECT COUNT(*) FROM chunks WHERE canary IS NOT NULL"),
            "users": one("SELECT COUNT(*) FROM users"),
            "groups": one("SELECT COUNT(*) FROM groups"),
            "memberships": one("SELECT COUNT(*) FROM memberships"),
            "chunks_with_acl_override": one(
                "SELECT COUNT(*) FROM chunks WHERE acl_override = 1"
            ),
            "deny_rules": one("SELECT COUNT(*) FROM chunk_acl WHERE effect = 'deny'"),
            "validation_problems": validate(conn),
        }
    finally:
        conn.close()


def build(
    db_path: Path, out_path: Path, k: int = DEFAULT_K, mutations: int = 48
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "corpus": corpus_facts(db_path),
        "adversarial": run_suite(db_path, k=k),
        "freshness": freshness.report(db_path, k=k, mutations=mutations),
        "quality": quality.report(db_path, k=k),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
