"""`q bench`: measure speed and quiz accuracy of installed models on this machine."""

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from q import bench as benchlib
from q import llm

console = Console()
DATA = Path(__file__).resolve().parents[3] / "bench" / "data"


def bench(
    models: list[str] = typer.Argument(..., help="Ollama model tags to compare."),
    out: Path = typer.Option(Path("results/bench"), "--out", "-o", help="Folder for per-model JSON."),
    data: Path = typer.Option(DATA, "--data", help="Folder with mmlu_500.jsonl and gsm8k_250.jsonl."),
    limit: int | None = typer.Option(None, "--limit", help="Use only the first N questions (quick check)."),
) -> None:
    """Compare models, for example: q bench qwen2.5:7b-instruct-q4_K_M qwen2.5:7b-instruct-q8_0"""
    installed = set(llm.list_models())
    missing = [m for m in models if m not in installed]
    if missing:
        console.print(f"[red]Not installed: {', '.join(missing)}. Pull them with ollama pull.[/red]")
        raise typer.Exit(1)
    table = Table("Model", "Size GB", "MMLU", "GSM8K", "Quiz avg", "Tokens/s", "Load s")
    rows = []
    for m in models:
        with console.status(f"Benchmarking {m}..."):
            r = benchlib.run_model(m, data, out, limit=limit)
        rows.append({**r.__dict__, "quiz_acc": r.quiz_acc})
        table.add_row(
            m,
            f"{r.size_gb:.2f}",
            f"{r.mmlu_acc:.1%}",
            f"{r.gsm8k_acc:.1%}",
            f"{r.quiz_acc:.1%}",
            f"{r.decode_tps:.1f}",
            f"{r.load_s:.1f}",
        )
        console.print(f"[dim]{m}: done in {r.seconds:.0f} s[/dim]")
    console.print(table)
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
