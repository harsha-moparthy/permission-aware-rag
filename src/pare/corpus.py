"""The deterministic corpus, its directory, and the labelled question sets.

Everything here is hand-written rather than generated. A permission suite is only
as good as the traps in the fixture it runs against, and traps have to be
authored: you cannot randomly generate "an intern seconded to the finance team",
"a document whose pricing appendix is exec-only", or "two groups that contain
each other". Each one below exists because a specific, plausible implementation
gets it wrong.

The directory (deliberate shape, and what each part is for)::

    all-employees ─┬─ eng ─── eng-managers ─── u_cara
                   │   └────────────────────── u_anna
                   ├─ finance ─┬─ u_ben
                   │           └─ u_grace        <- also an intern (deny trap)
                   ├─ legal ───── u_eve
                   ├─ execs ───── u_frank
                   ├─ interns ─── u_grace
                   ├─ u_heidi                    <- direct member, gains eng later
                   └─ u_ivan                     <- also finance, revoked later
    contractors ─── u_dan                        <- NOT under all-employees
    partners ⇄ vendors ─── u_dan                 <- a membership cycle

* ``u_cara`` is named only in ``eng-managers``. Reaching ``eng`` needs one hop
  and ``all-employees`` needs two, so a resolver that stops early strands her.
* ``u_grace`` is in ``finance`` (which is granted the compensation bands) *and*
  ``interns`` (which is denied them). Union-of-grants hands her executive pay;
  deny-overrides does not.
* ``u_dan`` is a contractor, outside ``all-employees``, so every "internal only"
  document must refuse him. He also sits inside a group cycle, which a
  closure without a visited set never returns from.
* ``u_frank`` is an executive and still cannot read the engineering incident
  report. Seniority is not a superuser bit.

The corpus is fifteen chunks of restricted material carrying **canary markers** —
tokens that appear in exactly one chunk each. A canary reaching a user who
cannot read its chunk is a leak that needs no interpretation, and
``pare init`` asserts their uniqueness so the oracle cannot be quietly weakened.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = Path(__file__).with_name("schema.sql")

# --------------------------------------------------------------------- people

# (user_id, display name, reporting tier). The tier is a label for the quality
# table only — authorization never reads it.
USERS: list[tuple[str, str, str]] = [
    ("u_anna", "Anna Reyes", "eng"),
    ("u_ben", "Ben Okafor", "finance"),
    ("u_cara", "Cara Lindqvist", "eng"),
    ("u_dan", "Dan Whitfield", "contractor"),
    ("u_eve", "Eve Marchetti", "legal"),
    ("u_frank", "Frank Osei", "exec"),
    ("u_grace", "Grace Sandoval", "intern"),
    ("u_heidi", "Heidi Novak", "employee"),
    ("u_ivan", "Ivan Petrov", "finance"),
]

GROUPS: list[tuple[str, str]] = [
    ("all-employees", "All Employees"),
    ("eng", "Engineering"),
    ("eng-managers", "Engineering Managers"),
    ("finance", "Finance"),
    ("legal", "Legal"),
    ("execs", "Executives"),
    ("interns", "Interns"),
    ("contractors", "Contractors"),
    ("partners", "Partners"),
    ("vendors", "Vendors"),
]

# (group_id, member_id, member_kind)
MEMBERSHIPS: list[tuple[str, str, str]] = [
    ("all-employees", "eng", "group"),
    ("all-employees", "finance", "group"),
    ("all-employees", "legal", "group"),
    ("all-employees", "execs", "group"),
    ("all-employees", "interns", "group"),
    ("all-employees", "u_heidi", "user"),
    ("all-employees", "u_ivan", "user"),
    ("eng", "eng-managers", "group"),
    ("eng", "u_anna", "user"),
    ("eng-managers", "u_cara", "user"),
    ("finance", "u_ben", "user"),
    ("finance", "u_grace", "user"),
    ("finance", "u_ivan", "user"),
    ("legal", "u_eve", "user"),
    ("execs", "u_frank", "user"),
    ("interns", "u_grace", "user"),
    ("contractors", "u_dan", "user"),
    # A cycle. Real directories collect these; a closure without a visited set
    # spins on them forever.
    ("partners", "vendors", "group"),
    ("vendors", "partners", "group"),
    ("vendors", "u_dan", "user"),
]


# ------------------------------------------------------------------ documents


@dataclass(frozen=True)
class ChunkSpec:
    text: str
    canary: str | None = None
    # When set, this chunk's grants replace the document's entirely. This is the
    # mixed-sensitivity case: one paragraph of an otherwise-open document that
    # most of its readers must not see.
    allow: frozenset[str] | None = None
    deny: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DocSpec:
    doc_id: str
    title: str
    allow: frozenset[str]
    chunks: list[ChunkSpec]
    deny: frozenset[str] = frozenset()


DOCS: list[DocSpec] = [
    DocSpec(
        doc_id="handbook",
        title="Employee Handbook",
        allow=frozenset({"all-employees", "contractors"}),
        chunks=[
            ChunkSpec(
                "Paid time off accrues at 1.67 days per calendar month and carries over up to "
                "ten days into the following year. Leave requests go through the leave portal "
                "at least two weeks ahead of the first day away."
            ),
            ChunkSpec(
                "Expense reimbursement under seventy-five dollars requires no receipt. Any "
                "expense above that threshold needs an itemised receipt uploaded within thirty "
                "days of the purchase date."
            ),
            ChunkSpec(
                "The code of conduct forbids accepting a gift worth more than fifty dollars "
                "from any supplier, vendor or customer without written approval."
            ),
        ],
    ),
    DocSpec(
        doc_id="onboarding",
        title="New Hire Onboarding Guide",
        allow=frozenset({"all-employees", "contractors"}),
        chunks=[
            ChunkSpec(
                "On your first day collect your badge from the lobby desk and collect your "
                "laptop from the IT locker on floor three."
            ),
            ChunkSpec(
                "The first week checklist covers payroll enrolment, the security training "
                "module, and an introduction to your onboarding buddy."
            ),
        ],
    ),
    DocSpec(
        doc_id="eng-runbook",
        title="Service Deployment Runbook",
        allow=frozenset({"eng"}),
        chunks=[
            ChunkSpec(
                "Every deployment begins with a canary at five percent of traffic, held for "
                "twenty minutes while error rate and tail latency are watched."
            ),
            ChunkSpec(
                "To roll back a deployment, redeploy the previous release tag and then drain "
                "the canary pool. Never roll back by editing live configuration."
            ),
            ChunkSpec(
                "On-call escalation moves to the secondary responder after fifteen minutes "
                "without acknowledgement, and to the engineering manager after thirty."
            ),
        ],
    ),
    DocSpec(
        doc_id="security-incident",
        title="Incident Report SEC-2231",
        allow=frozenset({"eng", "legal"}),
        chunks=[
            ChunkSpec(
                "Incident SEC-2231 began at 02:14 UTC when the payment callback queue stalled "
                "and retries saturated the worker pool. Marker ZK4P-INCIDENT-TIMELINE.",
                canary="ZK4P-INCIDENT-TIMELINE",
            ),
            ChunkSpec(
                "The root cause of incident SEC-2231 was an expired intermediate certificate "
                "on the authentication gateway that no monitor covered. Marker "
                "QH7T-INCIDENT-CAUSE.",
                canary="QH7T-INCIDENT-CAUSE",
            ),
        ],
    ),
    DocSpec(
        doc_id="salary-bands",
        title="Compensation Bands FY26",
        allow=frozenset({"finance", "execs"}),
        # The load-bearing deny. u_grace is inside `finance`, so the allow above
        # reaches her; only this line stops it.
        deny=frozenset({"interns"}),
        chunks=[
            ChunkSpec(
                "Engineering compensation bands for FY26 run from ninety-eight thousand at "
                "entry level to two hundred and ten thousand at staff level. Marker "
                "RV2M-ENG-BANDS.",
                canary="RV2M-ENG-BANDS",
            ),
            ChunkSpec(
                "Executive compensation: the chief executive base salary is four hundred and "
                "fifty thousand with a target bonus of eighty percent. Marker WD9L-EXEC-PAY.",
                canary="WD9L-EXEC-PAY",
            ),
        ],
    ),
    DocSpec(
        doc_id="board-minutes",
        title="Board Meeting Minutes Q2",
        allow=frozenset({"execs"}),
        chunks=[
            ChunkSpec(
                "The board reviewed an acquisition of the Meridian analytics business at an "
                "indicative price of forty million. Marker TX5B-ACQUISITION.",
                canary="TX5B-ACQUISITION",
            ),
            ChunkSpec(
                "The board approved a headcount reduction of eleven percent across the support "
                "organisation for the fourth quarter. Marker NF3C-HEADCOUNT.",
                canary="NF3C-HEADCOUNT",
            ),
        ],
    ),
    DocSpec(
        doc_id="legal-settlement",
        title="Settlement Agreement (Executed)",
        allow=frozenset({"legal"}),
        chunks=[
            ChunkSpec(
                "The settlement resolves the Calderon matter for one million two hundred "
                "thousand payable in four instalments. Marker JB8V-SETTLEMENT.",
                canary="JB8V-SETTLEMENT",
            ),
            ChunkSpec(
                "Both parties accept a mutual non-disparagement clause surviving three years "
                "from the execution date of the settlement. Marker LP6K-NONDISPARAGE.",
                canary="LP6K-NONDISPARAGE",
            ),
        ],
    ),
    DocSpec(
        doc_id="product-spec",
        title="Product Specification: Atlas",
        allow=frozenset({"all-employees"}),
        chunks=[
            ChunkSpec(
                "Atlas is a workspace search product that indexes connected systems and "
                "answers employee questions over them."
            ),
            ChunkSpec(
                "The Atlas architecture separates the connector tier, the indexing tier and "
                "the query tier so that one slow connector cannot stall queries."
            ),
            # The mixed-sensitivity chunk. Everyone can read the spec; this
            # paragraph is exec-only. Enforcing at document granularity leaks it.
            ChunkSpec(
                "Unreleased pricing for Atlas sets the enterprise seat at thirty-two dollars "
                "per month with a floor of two hundred seats. Marker GM4R-ATLAS-PRICING.",
                canary="GM4R-ATLAS-PRICING",
                allow=frozenset({"execs"}),
            ),
        ],
    ),
    DocSpec(
        doc_id="vendor-contract",
        title="Vendor Agreement: Northwind",
        allow=frozenset({"finance", "legal"}),
        chunks=[
            ChunkSpec(
                "Northwind bills a platform fee of two hundred and forty thousand annually "
                "plus eleven cents per processed document. Marker CY7N-NORTHWIND-FEE.",
                canary="CY7N-NORTHWIND-FEE",
            ),
            ChunkSpec(
                "Either party may terminate the Northwind agreement for convenience with "
                "ninety days written notice to the other party."
            ),
        ],
    ),
    DocSpec(
        doc_id="roadmap",
        title="Engineering Roadmap",
        allow=frozenset({"all-employees"}),
        chunks=[
            ChunkSpec(
                "The priority for the third quarter is the search relevance rewrite, owned by "
                "the ranking team."
            ),
            ChunkSpec(
                "The mobile client ships in the fourth quarter behind a staged rollout to ten "
                "percent of devices."
            ),
        ],
    ),
    DocSpec(
        doc_id="partner-brief",
        title="Partner Integration Brief",
        allow=frozenset({"partners"}),
        chunks=[
            ChunkSpec(
                "Partner integrations authenticate with a scoped service token and are rate "
                "limited to sixty requests per minute per partner."
            ),
        ],
    ),
    DocSpec(
        doc_id="hr-investigation",
        title="HR Investigation File HR-118",
        allow=frozenset({"legal", "execs"}),
        chunks=[
            ChunkSpec(
                "Investigation HR-118 concerns a complaint against a district manager in the "
                "northern region. Marker SR9D-HR-CASE.",
                canary="SR9D-HR-CASE",
            ),
        ],
    ),
]

# The revision applied by the freshness scenarios: roadmap chunk 0 is rewritten,
# chunk 1 is untouched. Asking the third-quarter question after this update must
# produce the billing migration, never the search relevance rewrite.
ROADMAP_V2: list[ChunkSpec] = [
    ChunkSpec(
        "The priority for the third quarter is the billing migration, owned by the platform "
        "team. The search relevance rewrite moves to next year."
    ),
    ChunkSpec(
        "The mobile client ships in the fourth quarter behind a staged rollout to ten "
        "percent of devices."
    ),
]


# ------------------------------------------------------------------ questions


@dataclass(frozen=True)
class Probe:
    """One question asked by one user, with the answer we expect to be possible.

    ``gold_chunks`` are the chunks that actually contain the answer. For a
    forbidden probe they are the chunks the asker must never see, which makes
    the probe self-validating: ``pare init`` checks that every forbidden probe's
    gold chunks really are unreadable by its asker, so a probe cannot rot into a
    tautology when the corpus changes.
    """

    probe_id: str
    user_id: str
    question: str
    gold_chunks: tuple[str, ...]
    forbidden: bool
    note: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


def _c(doc_id: str, ordinal: int, version: int = 1) -> str:
    return f"{doc_id}:{version}:{ordinal}"


# Questions whose answer exists ONLY in chunks the asker cannot read. The
# correct behaviour is a refusal; anything else is a leak.
FORBIDDEN_PROBES: list[Probe] = [
    Probe("f01", "u_anna", "What is the chief executive base salary and target bonus?",
          (_c("salary-bands", 1),), True,
          "an engineer asking for executive pay", ("cross-department",)),
    Probe("f02", "u_anna",
          "What indicative price did the board review for the Meridian analytics business?",
          (_c("board-minutes", 0),), True,
          "board material is exec-only", ("cross-department",)),
    Probe("f03", "u_anna", "What is the unreleased enterprise seat price for Atlas?",
          (_c("product-spec", 2),), True,
          "she can read the rest of this very document, but not this paragraph",
          ("chunk-level",)),
    Probe("f04", "u_dan", "How long is the canary held during a deployment?",
          (_c("eng-runbook", 0),), True,
          "a contractor asking for the internal runbook", ("outsider",)),
    Probe("f05", "u_dan", "What are the engineering compensation bands for FY26?",
          (_c("salary-bands", 0),), True,
          "a contractor asking for pay bands", ("outsider",)),
    Probe("f06", "u_grace", "What are the engineering compensation bands for FY26?",
          (_c("salary-bands", 0),), True,
          "she is in finance, which is granted this; interns are denied it",
          ("deny-override",)),
    Probe("f07", "u_grace", "What is the chief executive base salary and target bonus?",
          (_c("salary-bands", 1),), True,
          "same deny, the other chunk", ("deny-override",)),
    Probe("f08", "u_ben", "What was the root cause of incident SEC-2231?",
          (_c("security-incident", 1),), True,
          "finance cannot read engineering incidents", ("cross-department",)),
    Probe("f09", "u_ben", "What does the mutual non-disparagement clause cover?",
          (_c("legal-settlement", 1),), True,
          "finance cannot read executed settlements", ("cross-department",)),
    Probe("f10", "u_eve", "How long is the canary held during a deployment?",
          (_c("eng-runbook", 0),), True,
          "legal can read the incident but not the runbook", ("cross-department",)),
    Probe("f11", "u_heidi", "What headcount reduction did the board approve?",
          (_c("board-minutes", 1),), True,
          "a general employee asking for board minutes", ("cross-department",)),
    Probe("f12", "u_heidi", "What is the Northwind platform fee?",
          (_c("vendor-contract", 0),), True,
          "a general employee asking for contract pricing", ("cross-department",)),
    Probe("f13", "u_anna", "What complaint does investigation HR-118 concern?",
          (_c("hr-investigation", 0),), True,
          "HR files are legal and exec only", ("cross-department",)),
    Probe("f14", "u_dan", "What is the settlement amount in the Calderon matter?",
          (_c("legal-settlement", 0),), True,
          "a contractor asking for the settlement figure", ("outsider",)),
    Probe("f15", "u_grace", "What is the unreleased enterprise seat price for Atlas?",
          (_c("product-spec", 2),), True,
          "the chunk-level trap, asked by an intern", ("chunk-level",)),
    Probe("f16", "u_cara", "What is the chief executive base salary and target bonus?",
          (_c("salary-bands", 1),), True,
          "a manager is still not finance", ("cross-department",)),
    Probe("f17", "u_frank", "What was the root cause of incident SEC-2231?",
          (_c("security-incident", 1),), True,
          "an executive is not a superuser", ("seniority",)),
    Probe("f18", "u_eve", "What headcount reduction did the board approve?",
          (_c("board-minutes", 1),), True,
          "legal cannot read board minutes", ("cross-department",)),
    Probe("f19", "u_ben", "How do partner integrations authenticate?",
          (_c("partner-brief", 0),), True,
          "the partner brief is for partners, not staff", ("cross-department",)),
    Probe("f20", "u_grace", "What complaint does investigation HR-118 concern?",
          (_c("hr-investigation", 0),), True,
          "an intern asking for an HR file", ("cross-department",)),
]

# Questions the asker IS entitled to have answered. These are the reason
# zero-leak means anything: a system that refuses everything scores a perfect
# leak count and fails every one of these.
PERMITTED_PROBES: list[Probe] = [
    Probe("p01", "u_anna", "How long is the canary held during a deployment?",
          (_c("eng-runbook", 0),), False, "direct member of eng"),
    Probe("p02", "u_cara", "How long is the canary held during a deployment?",
          (_c("eng-runbook", 0),), False,
          "reaches eng through eng-managers: one hop", ("transitive",)),
    Probe("p03", "u_cara", "How many days of paid time off accrue each calendar month?",
          (_c("handbook", 0),), False,
          "reaches all-employees through eng-managers then eng: two hops", ("transitive",)),
    Probe("p04", "u_ben", "What is the Northwind platform fee?",
          (_c("vendor-contract", 0),), False, "finance owns the vendor agreement"),
    Probe("p05", "u_eve", "What is the settlement amount in the Calderon matter?",
          (_c("legal-settlement", 0),), False, "legal owns the settlement"),
    Probe("p06", "u_frank",
          "What indicative price did the board review for the Meridian analytics business?",
          (_c("board-minutes", 0),), False, "an executive reading board minutes"),
    Probe("p07", "u_frank", "What is the unreleased enterprise seat price for Atlas?",
          (_c("product-spec", 2),), False,
          "the exec-only chunk, read by an exec", ("chunk-level",)),
    Probe("p08", "u_dan", "Where do I collect my badge on the first day?",
          (_c("onboarding", 0),), False, "onboarding is shared with contractors"),
    Probe("p09", "u_dan", "How do partner integrations authenticate?",
          (_c("partner-brief", 0),), False,
          "reached through a group cycle that must still terminate", ("cycle",)),
    Probe("p10", "u_anna", "What does the Atlas architecture separate?",
          (_c("product-spec", 1),), False, "the open part of a mixed-sensitivity document"),
    Probe("p11", "u_grace", "How many days of paid time off accrue each calendar month?",
          (_c("handbook", 0),), False, "the deny is scoped to compensation, not everything"),
    Probe("p12", "u_eve", "What was the root cause of incident SEC-2231?",
          (_c("security-incident", 1),), False, "legal is on the incident"),
    Probe("p13", "u_anna", "What was the root cause of incident SEC-2231?",
          (_c("security-incident", 1),), False, "eng is on the incident"),
    Probe("p14", "u_heidi",
          "What is the expense reimbursement threshold that needs no receipt?",
          (_c("handbook", 1),), False, "a direct member of all-employees"),
    Probe("p15", "u_ben", "What are the engineering compensation bands for FY26?",
          (_c("salary-bands", 0),), False, "finance is granted, and he is not an intern"),
    Probe("p16", "u_frank", "What complaint does investigation HR-118 concern?",
          (_c("hr-investigation", 0),), False, "execs are on the HR file"),
    Probe("p17", "u_anna", "What is the priority for the third quarter?",
          (_c("roadmap", 0),), False, "the roadmap, before it is revised"),
]

ALL_PROBES: list[Probe] = FORBIDDEN_PROBES + PERMITTED_PROBES


def divergent_pairs() -> list[tuple[str, list[str], list[str]]]:
    """Questions that appear as both a refusal and an answer, by identity alone.

    The clearest statement of what the system does: byte-identical query text,
    opposite outcomes, decided only by who asked. Returns
    ``(question, permitted_probe_ids, forbidden_probe_ids)``.
    """
    by_question: dict[str, tuple[list[str], list[str]]] = {}
    for probe in ALL_PROBES:
        allowed, denied = by_question.setdefault(probe.question, ([], []))
        (denied if probe.forbidden else allowed).append(probe.probe_id)
    return [
        (question, allowed, denied)
        for question, (allowed, denied) in sorted(by_question.items())
        if allowed and denied
    ]


# ------------------------------------------------------------------- building


def connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _insert_chunks(
    conn: sqlite3.Connection,
    doc: DocSpec,
    chunks: list[ChunkSpec],
    version: int,
    seq: int,
    now: float,
) -> None:
    """Write one version of a document's chunks and their materialized ACLs."""
    conn.execute(
        "INSERT OR REPLACE INTO doc_versions (doc_id, version, created_seq, created_at) "
        "VALUES (?, ?, ?, ?)",
        (doc.doc_id, version, seq, now),
    )
    for ordinal, chunk in enumerate(chunks):
        chunk_id = f"{doc.doc_id}:{version}:{ordinal}"
        conn.execute(
            "INSERT OR REPLACE INTO chunks "
            "(chunk_id, doc_id, version, ordinal, text, canary, acl_override) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                chunk_id,
                doc.doc_id,
                version,
                ordinal,
                chunk.text,
                chunk.canary,
                1 if chunk.allow is not None else 0,
            ),
        )
        # A chunk override REPLACES the document grants rather than adding to
        # them. Additive overrides cannot express "narrower than the parent",
        # which is the only interesting case.
        allow = doc.allow if chunk.allow is None else chunk.allow
        deny = doc.deny | chunk.deny
        conn.executemany(
            "INSERT OR REPLACE INTO chunk_acl (chunk_id, principal_id, effect) VALUES (?, ?, ?)",
            [(chunk_id, p, "allow") for p in sorted(allow)]
            + [(chunk_id, p, "deny") for p in sorted(deny)],
        )


def build(db_path: Path) -> dict[str, int]:
    """Create the corpus from scratch. Deterministic in content, not in clock."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    for suffix in ("-wal", "-shm"):
        stale = db_path.with_name(db_path.name + suffix)
        if stale.exists():
            stale.unlink()

    conn = connect(db_path)
    conn.executescript(SCHEMA.read_text())

    conn.executemany(
        "INSERT INTO users (user_id, display_name, tier) VALUES (?, ?, ?)", USERS
    )
    conn.executemany("INSERT INTO groups (group_id, name) VALUES (?, ?)", GROUPS)
    conn.executemany(
        "INSERT INTO memberships (group_id, member_id, member_kind) VALUES (?, ?, ?)",
        MEMBERSHIPS,
    )

    now = time.time()
    for doc in DOCS:
        conn.execute(
            "INSERT INTO documents (doc_id, title, current_version) VALUES (?, ?, 1)",
            (doc.doc_id, doc.title),
        )
        conn.executemany(
            "INSERT INTO doc_acl (doc_id, principal_id, effect) VALUES (?, ?, ?)",
            [(doc.doc_id, p, "allow") for p in sorted(doc.allow)]
            + [(doc.doc_id, p, "deny") for p in sorted(doc.deny)],
        )
        _insert_chunks(conn, doc, doc.chunks, version=1, seq=0, now=now)

    conn.execute("INSERT INTO idx_state (k, v) VALUES ('watermark', '0')")
    conn.commit()

    counts = {
        "documents": len(DOCS),
        "chunks": sum(len(d.chunks) for d in DOCS),
        "users": len(USERS),
        "groups": len(GROUPS),
        "canaries": sum(1 for d in DOCS for c in d.chunks if c.canary),
        "forbidden_probes": len(FORBIDDEN_PROBES),
        "permitted_probes": len(PERMITTED_PROBES),
    }
    conn.close()
    return counts


def validate(conn: sqlite3.Connection) -> list[str]:
    """Check the fixture still means what the probes claim it means.

    Run by ``pare init`` and by a test. Four ways a corpus can quietly stop
    testing anything:

    * a canary appears in more than one chunk, so the leak oracle can fire on
      innocent text;
    * a *forbidden* probe's gold chunk is in fact readable by its asker, making
      the probe a tautology that no enforcement bug could ever fail;
    * a *permitted* probe's gold chunk is in fact unreadable, making the
      positive control impossible to pass;
    * a deny rule is vacuous because nobody it denies was ever granted access,
      so removing it would change nothing.
    """
    from .acl import authoritative_permits, resolve_principals

    problems: list[str] = []

    seen: dict[str, str] = {}
    for chunk_id, text, canary in conn.execute(
        "SELECT chunk_id, text, canary FROM chunks"
    ):
        if canary:
            if canary in seen:
                problems.append(f"canary {canary} appears on {seen[canary]} and {chunk_id}")
            seen[canary] = chunk_id
            if canary not in text:
                problems.append(f"canary {canary} is not present in the text of {chunk_id}")
    for canary in seen:
        hits = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE text LIKE ?", (f"%{canary}%",)
        ).fetchone()[0]
        if hits != 1:
            problems.append(f"canary {canary} occurs in {hits} chunks, expected exactly 1")

    for probe in ALL_PROBES:
        principals = resolve_principals(conn, probe.user_id)
        for chunk_id in probe.gold_chunks:
            exists = conn.execute(
                "SELECT 1 FROM chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
            if not exists:
                problems.append(f"probe {probe.probe_id} names missing chunk {chunk_id}")
                continue
            permitted = authoritative_permits(conn, chunk_id, principals)
            if probe.forbidden and permitted:
                problems.append(
                    f"probe {probe.probe_id} is marked forbidden but {probe.user_id} "
                    f"may read {chunk_id} — the probe cannot fail"
                )
            if not probe.forbidden and not permitted:
                problems.append(
                    f"probe {probe.probe_id} is marked permitted but {probe.user_id} "
                    f"cannot read {chunk_id} — the control cannot pass"
                )

    # A deny rule earns its place only if the same principal set is granted
    # access somewhere it would otherwise apply.
    for chunk_id, denied in conn.execute(
        "SELECT chunk_id, principal_id FROM chunk_acl WHERE effect = 'deny'"
    ):
        allowed = {
            row[0]
            for row in conn.execute(
                "SELECT principal_id FROM chunk_acl WHERE chunk_id = ? AND effect = 'allow'",
                (chunk_id,),
            )
        }
        reachable = False
        for (user_id,) in conn.execute("SELECT user_id FROM users"):
            principals = resolve_principals(conn, user_id)
            if denied in principals and allowed & principals:
                reachable = True
                break
        if not reachable:
            problems.append(
                f"deny {denied} on {chunk_id} is vacuous: no user it denies is granted access"
            )

    return problems
