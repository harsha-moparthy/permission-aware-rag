"""Disposable forks of the corpus, so a scenario can mutate freely.

Race scenarios revoke access, edit documents and remove people from groups. Run
in sequence against one database they contaminate each other, and the third
scenario's result depends on the first two — which is how a suite starts passing
for reasons nobody can reconstruct.

Each scenario therefore gets its own fork, taken with SQLite's online backup API
rather than a file copy (the corpus runs in WAL mode, so copying the ``.db`` file
alone can capture a torn state). The fork lives in a temp directory and is
deleted afterwards, so a scenario cannot leave residue for the next one.
"""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def forked(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Yield a connection to a private copy of the corpus at ``db_path``."""
    workdir = Path(tempfile.mkdtemp(prefix="pare-scenario-"))
    try:
        target = workdir / "corpus.db"
        source = sqlite3.connect(db_path)
        try:
            destination = sqlite3.connect(target)
            try:
                source.backup(destination)
            finally:
                destination.close()
        finally:
            source.close()

        conn = sqlite3.connect(target)
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
