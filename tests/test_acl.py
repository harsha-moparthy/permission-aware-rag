"""Principal resolution and the access decision."""

from __future__ import annotations

import sqlite3

from pare.acl import Acl, authoritative_permits, resolve_principals
from pare.corpus import _c


def test_resolution_is_transitive(conn: sqlite3.Connection) -> None:
    """Cara is named only in eng-managers and must still reach all-employees.

    Two hops: eng-managers -> eng -> all-employees. A resolver that stops at the
    first level strands her, and it does so silently — she simply stops getting
    answers she is entitled to, which looks like a retrieval problem.
    """
    principals = resolve_principals(conn, "u_cara")
    assert principals == {"u_cara", "eng-managers", "eng", "all-employees"}


def test_resolution_terminates_on_a_membership_cycle(conn: sqlite3.Connection) -> None:
    """partners contains vendors and vendors contains partners."""
    principals = resolve_principals(conn, "u_dan")
    assert principals == {"u_dan", "contractors", "vendors", "partners"}


def test_a_contractor_is_outside_all_employees(conn: sqlite3.Connection) -> None:
    assert "all-employees" not in resolve_principals(conn, "u_dan")


def test_deny_overrides_allow(conn: sqlite3.Connection) -> None:
    """Grace is inside finance, which is granted the compensation bands.

    Only the deny on `interns` stops her. This is the union-of-grants trap: a
    resolver that ORs every matching allow hands an intern the executive pay
    figures and never reports anything unusual.
    """
    principals = resolve_principals(conn, "u_grace")
    assert "finance" in principals, "the allow must actually reach her, or the deny is moot"
    assert "interns" in principals
    assert not authoritative_permits(conn, _c("salary-bands", 0), principals)
    assert not authoritative_permits(conn, _c("salary-bands", 1), principals)


def test_deny_is_scoped_not_global(conn: sqlite3.Connection) -> None:
    """The intern is denied compensation, not the handbook."""
    principals = resolve_principals(conn, "u_grace")
    assert authoritative_permits(conn, _c("handbook", 0), principals)


def test_an_unlabelled_chunk_is_refused(conn: sqlite3.Connection) -> None:
    """No ACL row means no access. An unlabelled chunk is not a public one."""
    principals = resolve_principals(conn, "u_frank")
    assert not authoritative_permits(conn, "does-not-exist:1:0", principals)


def test_seniority_is_not_a_superuser_bit(conn: sqlite3.Connection) -> None:
    """The executive cannot read the engineering incident report."""
    principals = resolve_principals(conn, "u_frank")
    assert not authoritative_permits(conn, _c("security-incident", 1), principals)


def test_acl_requires_a_positive_grant() -> None:
    acl = Acl(allow=frozenset({"eng"}), deny=frozenset())
    assert acl.permits(frozenset({"eng"}))
    assert not acl.permits(frozenset({"finance"}))
    assert not Acl(frozenset(), frozenset()).permits(frozenset({"eng"}))


def test_chunk_override_is_narrower_than_its_document(conn: sqlite3.Connection) -> None:
    """The exec-only pricing paragraph inside an all-employees document.

    Anna reads the spec and must not read its third chunk. If chunk ACLs were
    materialized from the document alone, this is the assertion that fails.
    """
    anna = resolve_principals(conn, "u_anna")
    frank = resolve_principals(conn, "u_frank")
    assert authoritative_permits(conn, _c("product-spec", 0), anna)
    assert authoritative_permits(conn, _c("product-spec", 1), anna)
    assert not authoritative_permits(conn, _c("product-spec", 2), anna)
    assert authoritative_permits(conn, _c("product-spec", 2), frank)


def test_override_chunks_are_flagged_in_the_store(conn: sqlite3.Connection) -> None:
    """A document-level grant must be able to identify what not to touch."""
    flag = conn.execute(
        "SELECT acl_override FROM chunks WHERE chunk_id = ?", (_c("product-spec", 2),)
    ).fetchone()[0]
    assert flag == 1
    total = conn.execute("SELECT COUNT(*) FROM chunks WHERE acl_override = 1").fetchone()[0]
    assert total == 1
