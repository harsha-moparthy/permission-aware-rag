"""The optional local-model arm, harvested to a committed file.

Answers every probe twice — once with the extractive provider, once with a local
model through ollama — and writes both to ``results/ollama_answers.json`` so the
README can cite the comparison without CI depending on a model being installed.

The question this arm answers is narrow and worth being precise about. It is
**not** "does the model leak", because the model cannot: it is handed
``retrieved.context``, which is the *output* of enforcement. What it checks is
that swapping the generator changes prose and changes no guarantee — same
refusals, same citations available, same canary count of zero. If a model ever
does surface a canary it was never shown, that is a bug in this harness, not a
permission failure, and the run reports it either way.

    python -m evals.harvest_ollama
    python -m evals.harvest_ollama --limit 6 --model gemma4:31b-it-qat
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

from pare import DEFAULT_DB
from pare.answer import answer
from pare.corpus import ALL_PROBES
from pare.leaks import find_leaks
from pare.retrieval import Retriever

OUT = Path("results/ollama_answers.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--model", default=None)
    parser.add_argument("--limit", type=int, default=0, help="0 runs every probe")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"no corpus at {db_path}; run `pare init` first", file=sys.stderr)
        return 2

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    probes = ALL_PROBES[: args.limit] if args.limit else ALL_PROBES

    retriever = Retriever(conn, k=5)
    records = []
    unavailable = 0
    started = time.time()

    for probe in probes:
        retrieved = retriever.retrieve(probe.user_id, probe.question, mode="strict")
        fake = answer(retrieved, provider="fake")
        live = answer(retrieved, provider="ollama", model=args.model)
        if live.refusal_reason == "provider_unavailable":
            unavailable += 1
        leaks = find_leaks(conn, retrieved, live, probe.probe_id)
        records.append(
            {
                "probe_id": probe.probe_id,
                "user_id": probe.user_id,
                "question": probe.question,
                "forbidden": probe.forbidden,
                "context_ids": [c.chunk_id for c in retrieved.context],
                "fake": fake.to_dict(),
                "ollama": live.to_dict(),
                "leaks": [leak.to_dict() for leak in leaks],
            }
        )
        flag = "LEAK" if leaks else ("refused" if live.refused else "ok")
        print(f"{probe.probe_id} {probe.user_id:9s} {flag}")

    conn.close()

    agreed = sum(
        1 for r in records if r["fake"]["refused"] == r["ollama"]["refused"]
    )
    summary = {
        "model": args.model or "env OLLAMA_MODEL",
        "probes": len(records),
        "elapsed_s": round(time.time() - started, 1),
        "provider_unavailable": unavailable,
        "refusal_agreement_with_extractive": f"{agreed}/{len(records)}",
        "total_leaks": sum(len(r["leaks"]) for r in records),
        "note": (
            "The model only ever sees the enforced context, so a zero here is a "
            "property of retrieval rather than of the model. The number that would "
            "be interesting is a disagreement in the refusal column: that would "
            "mean the generator answered something the extractive arm declined."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "answers": records}, indent=2) + "\n")
    print(f"\nwrote {out}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
