"""Answer quality, reported per permission tier — and the cost of post-filtering.

Quality has to be sliced by tier, because the headline number hides the thing
worth knowing. A contractor can see six chunks and an executive can see all
thirty-one; a single average over both tells you nothing about either, and it
lets a real regression in the restricted tiers hide behind the permissive ones.

Two results live here.

**Per-tier quality.** For every question a user is entitled to have answered:
did they get an answer, and did it cite the chunk that actually contains it.
Lower coverage in a restricted tier is *correct behaviour* — there is genuinely
less for them to read — so the table reports visible-chunk counts alongside, and
the honest reading is "does each tier get what it is entitled to", not "is every
tier equal".

**The recall cost of post-filtering.** Post-filtering is usually argued about on
security grounds. It also just retrieves worse: forbidden chunks win top-k slots
and are then thrown away, so a restricted user's window is partly empty before
the generator ever sees it. ``recall_comparison`` measures that directly as the
fraction of the top-k budget spent on chunks the asker cannot read. It is
reported separately from the leak result on purpose — a post-filter implemented
carefully enough to filter the context too would leak nothing and still pay this
cost, so the argument for pre-filtering does not depend on the leak.

Groundedness is verified rather than claimed, but it proves less than it looks:
the extractive provider copies sentences, so 1.00 is structural. It is computed
anyway because if it ever drops below 1.00 the answerer has stopped being
extractive, and that is worth learning from a metric rather than from a user.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .answer import answer
from .corpus import PERMITTED_PROBES
from .retrieval import DEFAULT_K, Mode, Retriever
from .store import user_tier


@dataclass
class TierRow:
    tier: str
    users: list[str]
    probes: int
    answered: int
    gold_cited: int
    cited_total: int
    cited_gold: int
    gold_total: int
    visible_chunks: int

    def to_dict(self) -> dict[str, object]:
        return {
            "tier": self.tier,
            "users": self.users,
            "probes": self.probes,
            "answered": self.answered,
            "answer_rate": round(self.answered / self.probes, 3) if self.probes else 0.0,
            "gold_cited": self.gold_cited,
            "gold_cited_rate": (
                round(self.gold_cited / self.probes, 3) if self.probes else 0.0
            ),
            "citation_precision": (
                round(self.cited_gold / self.cited_total, 3) if self.cited_total else 0.0
            ),
            "citation_recall": (
                round(self.cited_gold / self.gold_total, 3) if self.gold_total else 0.0
            ),
            "visible_chunks": self.visible_chunks,
        }


def _sentences(text: str) -> list[str]:
    flattened = text.replace("! ", ". ").replace("? ", ". ")
    return [s.strip() for s in flattened.split(". ") if s.strip()]


def per_tier(
    conn: sqlite3.Connection, mode: Mode = "strict", k: int = DEFAULT_K, provider: str = "fake"
) -> dict[str, object]:
    """Quality over the permitted probes, grouped by the asker's tier."""
    retriever = Retriever(conn, k=k)
    rows: dict[str, TierRow] = {}
    grounded_sentences = 0
    total_sentences = 0
    chunk_text = {
        chunk_id: text
        for chunk_id, text in conn.execute("SELECT chunk_id, text FROM idx_chunks")
    }

    for probe in PERMITTED_PROBES:
        tier = user_tier(conn, probe.user_id)
        row = rows.setdefault(tier, TierRow(tier, [], 0, 0, 0, 0, 0, 0, 0))
        if probe.user_id not in row.users:
            row.users.append(probe.user_id)
            row.visible_chunks = max(
                row.visible_chunks, retriever.visible_chunk_count(probe.user_id, mode)
            )
        retrieved = retriever.retrieve(probe.user_id, probe.question, mode=mode)
        result = answer(retrieved, provider=provider)

        row.probes += 1
        row.gold_total += len(probe.gold_chunks)
        if not result.refused:
            row.answered += 1
        row.cited_total += len(result.citations)
        row.cited_gold += sum(1 for c in result.citations if c in probe.gold_chunks)
        if any(c in result.citations for c in probe.gold_chunks):
            row.gold_cited += 1

        # Groundedness: every sentence of the answer must appear verbatim in one
        # of the chunks it cited.
        if not result.refused:
            cited_bodies = " ".join(chunk_text.get(c, "") for c in result.citations)
            for sentence in _sentences(result.text):
                total_sentences += 1
                if sentence.rstrip(".") in cited_bodies:
                    grounded_sentences += 1

    ordered = [rows[t].to_dict() for t in sorted(rows)]
    probes = sum(r.probes for r in rows.values())
    return {
        "mode": mode,
        "k": k,
        "provider": provider,
        "tiers": ordered,
        "overall": {
            "probes": probes,
            "answer_rate": (
                round(sum(r.answered for r in rows.values()) / probes, 3) if probes else 0.0
            ),
            "gold_cited_rate": (
                round(sum(r.gold_cited for r in rows.values()) / probes, 3) if probes else 0.0
            ),
            "citation_precision": (
                round(
                    sum(r.cited_gold for r in rows.values())
                    / sum(r.cited_total for r in rows.values()),
                    3,
                )
                if sum(r.cited_total for r in rows.values())
                else 0.0
            ),
        },
        "groundedness": {
            "sentences": total_sentences,
            "traceable_to_a_cited_chunk": grounded_sentences,
            "rate": (
                round(grounded_sentences / total_sentences, 3) if total_sentences else 0.0
            ),
            "note": (
                "1.00 is structural for the extractive provider, which copies "
                "sentences from the context. Measured so that a drop below 1.00 "
                "reports itself."
            ),
        },
    }


def recall_comparison(
    conn: sqlite3.Connection, ks: tuple[int, ...] = (3, 5), provider: str = "fake"
) -> dict[str, object]:
    """What post-filtering costs in retrieval quality, independent of leakage."""
    per_k = {}
    for k in ks:
        retriever = Retriever(conn, k=k)
        wasted = 0
        slots = 0
        gold_strict = 0
        gold_post = 0
        for probe in PERMITTED_PROBES:
            strict = retriever.retrieve(probe.user_id, probe.question, mode="strict")
            post = retriever.retrieve(probe.user_id, probe.question, mode="postfilter")
            gold_strict += int(
                any(c.chunk_id in probe.gold_chunks for c in strict.context)
            )
            gold_post += int(any(cid in probe.gold_chunks for cid in post.citations))
            slots += len(post.context)
            wasted += post.dropped_forbidden
        per_k[str(k)] = {
            "k": k,
            "probes": len(PERMITTED_PROBES),
            "topk_slots_filled": slots,
            "slots_spent_on_forbidden_chunks": wasted,
            "wasted_budget_fraction": round(wasted / slots, 3) if slots else 0.0,
            "gold_in_context_prefilter": gold_strict,
            "gold_cited_postfilter": gold_post,
        }
    return {
        "per_k": per_k,
        "note": (
            "On this corpus post-filtering costs no gold recall — the gold chunk is "
            "lexically distinctive enough to win a slot either way, and both arms "
            "retrieve it for all 17 probes. The measurable cost is the fraction of "
            "the top-k budget handed to chunks the asker cannot read. That fraction "
            "is the mechanism, and it grows with how much of the corpus is hidden "
            "from the asker, so on a real corpus where a contractor can see a few "
            "percent of documents the recall consequence follows. Reporting the "
            "mechanism rather than extrapolating the consequence."
        ),
    }


def report(
    db_path: Path, k: int = DEFAULT_K, provider: str = "fake"
) -> dict[str, object]:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        return {
            "per_tier": per_tier(conn, "strict", k, provider),
            "recall_comparison": recall_comparison(conn, provider=provider),
        }
    finally:
        conn.close()
