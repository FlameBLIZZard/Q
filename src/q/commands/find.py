"""`q find`: search the files in a folder by keywords (BM25)."""

import time
from pathlib import Path

import typer
from rich.console import Console

from q import search

console = Console()


def find(
    query: str = typer.Argument(..., help="What to look for."),
    folder: Path = typer.Argument(Path("."), help="Folder to search (default: here)."),
    top: int = typer.Option(5, "--top", "-k", help="How many passages to show."),
) -> None:
    """Find the passages in a folder that best match a query, for example: q find "attention mask" ~/notes"""
    if not folder.is_dir():
        console.print(f"[red]Not a folder: {folder}[/red]")
        raise typer.Exit(1)
    t0 = time.perf_counter()
    index = search.BM25Index.from_folder(folder.resolve())
    t1 = time.perf_counter()
    results = index.search(query, k=top)
    t2 = time.perf_counter()
    files = len({p.path for p in index.passages})
    if not results:
        console.print(f"No matches in {files} files.")
        raise typer.Exit(1)
    for score, p in results:
        rel = p.path.relative_to(folder.resolve())
        console.print(f"[bold]{rel}[/bold] [dim]{p.where} · score {score:.2f}[/dim]")
        console.print(f"  {search.snippet(p.text, query)}", markup=False, highlight=False)
    console.print(
        f"[dim]{len(index.passages)} passages from {files} files indexed in {t1 - t0:.2f} s, "
        f"searched in {(t2 - t1) * 1000:.0f} ms[/dim]"
    )
