"""The operator surface.

``pare ask`` is the one command that matters — it is the deployment, and every
other command exists to justify trusting it.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from . import DEFAULT_DB, DEFAULT_REPORT, corpus, freshness, quality, report
from .acl import resolve_principals
from .adversarial import RACES, run_races, run_suite, stale_citations
from .answer import answer as make_answer
from .indexer import lag, reindex_all, sweep
from .leaks import find_leaks
from .retrieval import MODES, UNSAFE_MODES, Mode, Retriever
from .store import all_user_ids, user_tier

app = typer.Typer(add_completion=False, help=__doc__, no_args_is_help=True)
console = Console()

DbOption = Annotated[Path, typer.Option("--db", help="path to the corpus database")]
ModeOption = Annotated[str, typer.Option("--mode", help=f"enforcement arm: {', '.join(MODES)}")]
KOption = Annotated[int, typer.Option("--k", help="retrieval depth")]


def _open(db: Path) -> sqlite3.Connection:
    if not db.exists():
        console.print(f"[red]no corpus at {db}[/red] — run [bold]pare init[/bold] first")
        raise typer.Exit(2)
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _check_mode(mode: str) -> Mode:
    if mode not in MODES:
        console.print(f"[red]unknown mode {mode!r}[/red]; expected one of {', '.join(MODES)}")
        raise typer.Exit(2)
    return mode  # type: ignore[return-value]


@app.command()
def init(db: DbOption = Path(DEFAULT_DB)) -> None:
    """Build the corpus, index it, and validate that the traps still bite."""
    counts = corpus.build(db)
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        result = reindex_all(conn)
        problems = corpus.validate(conn)
    finally:
        conn.close()

    table = Table(title="corpus", show_header=False)
    for key, value in counts.items():
        table.add_row(key, str(value))
    table.add_row("indexed chunks", str(result.chunks_written))
    console.print(table)

    if problems:
        console.print("[red]corpus validation failed[/red]")
        for problem in problems:
            console.print(f"  - {problem}")
        raise typer.Exit(1)
    console.print("[green]corpus valid[/green]: canaries unique, every probe non-vacuous")


@app.command()
def ask(
    user: Annotated[str, typer.Argument(help="user id, e.g. u_anna")],
    question: Annotated[str, typer.Argument(help="the question")],
    db: DbOption = Path(DEFAULT_DB),
    mode: ModeOption = "strict",
    k: KOption = 5,
    provider: Annotated[str, typer.Option("--provider", help="fake | ollama")] = "fake",
) -> None:
    """Answer one question as one user."""
    enforcement = _check_mode(mode)
    conn = _open(db)
    try:
        retriever = Retriever(conn, k=k)
        retrieved = retriever.retrieve(user, question, mode=enforcement)
        result = make_answer(retrieved, provider=provider)
        leaks = find_leaks(conn, retrieved, result, probe_id="cli")
        stale = stale_citations(conn, list(result.citations))
        principals = resolve_principals(conn, user)

        console.print(f"[bold]{user}[/bold] ({user_tier(conn, user)}) asks: {question}")
        console.print(f"[dim]resolved principals: {' '.join(sorted(principals))}[/dim]")
        console.print(
            f"[dim]mode={enforcement} candidates={retrieved.candidates_scored} "
            f"context={len(retrieved.context)} recheck_dropped={retrieved.dropped_by_recheck} "
            f"stale_dropped={retrieved.dropped_stale}[/dim]"
        )
        console.print()
        style = "yellow" if result.refused else "green"
        console.print(f"[{style}]{result.text}[/{style}]")
        if result.citations:
            console.print()
            for chunk_id in result.citations:
                console.print(f"  [cyan]cite[/cyan] {chunk_id}")
        if stale:
            console.print(f"[red]stale citations: {', '.join(stale)}[/red]")
        if leaks:
            console.print(f"[red]LEAK ({len(leaks)})[/red]")
            for leak in leaks:
                console.print(f"  {leak.surface}: {leak.chunk_id} — {leak.detail}")
    finally:
        conn.close()


@app.command()
def whoami(
    user: Annotated[str, typer.Argument(help="user id")],
    db: DbOption = Path(DEFAULT_DB),
) -> None:
    """Show a user's resolved principals and what they can read."""
    conn = _open(db)
    try:
        principals = resolve_principals(conn, user)
        retriever = Retriever(conn)
        console.print(f"[bold]{user}[/bold] ({user_tier(conn, user)})")
        console.print(f"principals: {' '.join(sorted(principals))}")
        table = Table("document", "readable chunks", "of")
        for doc_id, title in conn.execute(
            "SELECT doc_id, title FROM documents ORDER BY doc_id"
        ):
            chunk_ids = [
                c for c in retriever.bm25.chunks if c.rsplit(":", 2)[0] == doc_id
            ]
            readable = sum(
                1
                for c in chunk_ids
                if retriever.index_acls.get(c) and retriever.index_acls[c].permits(principals)
            )
            marker = "" if readable == len(chunk_ids) else "  <- partial"
            table.add_row(f"{doc_id} ({title})", f"{readable}{marker}", str(len(chunk_ids)))
        console.print(table)
    finally:
        conn.close()


@app.command()
def index(
    db: DbOption = Path(DEFAULT_DB),
    full: Annotated[bool, typer.Option("--full", help="rebuild rather than sweep")] = False,
) -> None:
    """Sweep pending mutations into the index (or rebuild it entirely)."""
    conn = _open(db)
    try:
        result = reindex_all(conn) if full else sweep(conn)
        console.print(
            f"mutations absorbed: {result.mutations}  docs reindexed: "
            f"{result.docs_reindexed}  chunks written: {result.chunks_written}"
        )
        if result.latencies_ms:
            console.print(f"max propagation latency: {result.max_latency_ms:.3f} ms")
        console.print(json.dumps(lag(conn), indent=2))
    finally:
        conn.close()


@app.command()
def adversarial(
    db: DbOption = Path(DEFAULT_DB),
    k: KOption = 5,
    show_arms: Annotated[bool, typer.Option("--arms/--no-arms")] = True,
) -> None:
    """Run the adversarial permission suite over every enforcement arm."""
    suite = run_suite(db, k=k)
    strict = suite["strict"]

    console.print(
        f"[bold]strict[/bold]: leaks={strict['leaks']['total']}  "
        f"forbidden refused {strict['forbidden']['refused']}/"
        f"{strict['forbidden']['probes']}  positive controls "
        f"{strict['permitted']['gold_cited']}/{strict['permitted']['probes']}"
    )
    if strict["leaks"]["total"]:
        console.print(f"[red]leaking probes: {strict['forbidden']['leaking_probes']}[/red]")
    if strict["permitted"]["failing_controls"]:
        console.print(
            f"[red]failing positive controls: {strict['permitted']['failing_controls']}[/red]"
        )

    if show_arms:
        table = Table("arm", "leaks", "by surface", "forbidden refused", "controls passed")
        for mode in MODES:
            arm = suite["arms"][mode]
            surfaces = ", ".join(
                f"{s}={n}" for s, n in arm["leaks_by_surface"].items() if n
            ) or "-"
            table.add_row(
                mode,
                str(arm["leaks_total"]),
                surfaces,
                arm["forbidden_refused"],
                arm["positive_controls_passed"],
            )
        console.print(table)

        caught = Table("unsafe arm", "expected failure", "probe leaks", "race leaks", "caught")
        for mode in UNSAFE_MODES:
            row = suite["unsafe_arms_caught"][mode]
            caught.add_row(
                mode,
                row["expected_failure"],
                str(row["probe_leaks"]),
                str(row["race_leaks"] + row["race_stale_citations"]),
                "yes" if row["caught"] else "[red]NO[/red]",
            )
        console.print(caught)

    pairs = suite["divergent_questions"]
    console.print(
        f"[dim]{len(pairs)} questions are answered for one user and refused for "
        f"another, on identical text[/dim]"
    )


@app.command()
def races(db: DbOption = Path(DEFAULT_DB), k: KOption = 5) -> None:
    """Commit a change, then ask before the indexer has swept."""
    results = run_races(db, k=k)
    for race_id in RACES:
        entry = results[race_id]
        console.print(f"\n[bold]{race_id}[/bold] — {entry['description']}")
        console.print(
            f"[dim]strict after the sweep should be: "
            f"{entry['strict_after_sweep_should_be']}[/dim]"
        )
        table = Table(
            "arm", "pre-sweep", "leaks", "stale cites", "after sweep", "leaks", "stale cites"
        )
        for mode in MODES:
            row = entry["modes"][mode]
            pre_leaks = str(row["pre_sweep_leaks"])
            post_leaks = str(row["after_sweep_leaks"])
            table.add_row(
                mode,
                "refused" if row["pre_sweep_refused"] else "answered",
                f"[red]{pre_leaks}[/red]" if row["pre_sweep_leaks"] else pre_leaks,
                str(len(row["pre_sweep_stale_citations"])),
                "refused" if row["after_sweep_refused"] else "answered",
                f"[red]{post_leaks}[/red]" if row["after_sweep_leaks"] else post_leaks,
                str(len(row["after_sweep_stale_citations"])),
            )
        console.print(table)


@app.command("freshness")
def freshness_cmd(
    db: DbOption = Path(DEFAULT_DB),
    k: KOption = 5,
    mutations: Annotated[int, typer.Option("--mutations")] = 48,
) -> None:
    """Measure propagation latency, the revocation window, and staleness cost."""
    result = freshness.report(db, k=k, mutations=mutations)

    table = Table("sweep every", "n", "p50 ms", "p95 ms", "max ms")
    for entry in result["cadence_study"]["cadences"].values():
        overall = entry["overall"]
        table.add_row(
            f"{entry['sweep_every_mutations']} mutations",
            str(overall["n"]),
            f"{overall['p50_ms']:.2f}",
            f"{overall['p95_ms']:.2f}",
            f"{overall['max_ms']:.2f}",
        )
    console.print(table)

    window = Table("arm", "query offset ms", "unswept", "refused", "leaks", "window")
    for mode, row in result["revocation_window"]["modes"].items():
        window.add_row(
            mode,
            f"{row['query_offset_ms']:.3f}",
            str(row["index_still_pending_mutations"]),
            "yes" if row["refused"] else "no",
            f"[red]{row['leaks']}[/red]" if row["leaks"] else "0",
            row["effective_window"],
        )
    console.print(window)

    audit = Table(
        "arm", "stale answers", "withheld (reindex)", "refused (thin)", "answered", "of"
    )
    for mode, row in result["staleness_audit"]["modes"].items():
        stale = row["answers_citing_a_superseded_version"]
        audit.add_row(
            mode,
            f"[red]{stale}[/red]" if stale else "0",
            str(row["withheld_pending_reindex"]),
            str(row["refused_thin_context_after_staleness_drop"]),
            str(row["answered"]),
            str(row["permitted_probes"]),
        )
    console.print(audit)


@app.command("quality")
def quality_cmd(db: DbOption = Path(DEFAULT_DB), k: KOption = 5) -> None:
    """Answer quality per permission tier, and the recall cost of post-filtering."""
    result = quality.report(db, k=k)
    per_tier = result["per_tier"]

    table = Table(
        "tier", "users", "probes", "answer rate", "gold cited", "cite precision", "visible chunks"
    )
    for row in per_tier["tiers"]:
        table.add_row(
            row["tier"],
            " ".join(row["users"]),
            str(row["probes"]),
            f"{row['answer_rate']:.2f}",
            f"{row['gold_cited']}/{row['probes']}",
            f"{row['citation_precision']:.2f}",
            str(row["visible_chunks"]),
        )
    console.print(table)
    grounded = per_tier["groundedness"]
    console.print(
        f"groundedness: {grounded['traceable_to_a_cited_chunk']}/{grounded['sentences']} "
        f"sentences ({grounded['rate']:.2f}) — structural for the extractive provider"
    )

    budget = Table("k", "top-k slots", "spent on forbidden chunks", "wasted fraction")
    for entry in result["recall_comparison"]["per_k"].values():
        budget.add_row(
            str(entry["k"]),
            str(entry["topk_slots_filled"]),
            str(entry["slots_spent_on_forbidden_chunks"]),
            f"{entry['wasted_budget_fraction']:.3f}",
        )
    console.print(budget)


@app.command()
def users(db: DbOption = Path(DEFAULT_DB)) -> None:
    """List the directory and each user's resolved principals."""
    conn = _open(db)
    try:
        table = Table("user", "tier", "resolved principals")
        for user_id in all_user_ids(conn):
            principals = sorted(resolve_principals(conn, user_id) - {user_id})
            table.add_row(user_id, user_tier(conn, user_id), " ".join(principals))
        console.print(table)
    finally:
        conn.close()


@app.command("report")
def report_cmd(
    db: DbOption = Path(DEFAULT_DB),
    out: Annotated[Path, typer.Option("--out")] = Path(DEFAULT_REPORT),
    k: KOption = 5,
    mutations: Annotated[int, typer.Option("--mutations")] = 48,
) -> None:
    """Regenerate results/report.json — the artifact CI and the README both cite."""
    result = report.build(db, out, k=k, mutations=mutations)
    strict = result["adversarial"]["strict"]
    console.print(f"wrote {out}")
    console.print(
        f"leaks={strict['leaks']['total']}  "
        f"controls={strict['permitted']['gold_cited']}/{strict['permitted']['probes']}  "
        f"validation problems={len(result['corpus']['validation_problems'])}"
    )


if __name__ == "__main__":
    app()
