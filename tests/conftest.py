"""Shared fixtures.

The corpus is built once per session into a temp directory and treated as
read-only. Any test that needs to mutate takes a fork via ``pare.sandbox.forked``
— a test that revoked access on the shared database would change the answers of
every test that ran after it, and the failure would land somewhere unrelated.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from pare import corpus
from pare.indexer import reindex_all


@pytest.fixture(scope="session")
def db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("pare") / "corpus.db"
    corpus.build(path)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        reindex_all(conn)
    finally:
        conn.close()
    return path


@pytest.fixture
def conn(db_path: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
    finally:
        connection.close()
