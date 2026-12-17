"""`q sql`: ask a SQLite database a question in English; SQL-Sathi writes the query."""

from pathlib import Path

import typer
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table

from q import llm
from q import sql as sqllib

console = Console()


def sql(
    question: str = typer.Argument(..., help="The question, in English."),
    db: Path = typer.Option(..., "--db", "-d", help="The SQLite database file."),
    execute: bool = typer.Option(True, "--run/--no-run", help="Run the query (read-only) and show rows."),
    model: str = typer.Option(sqllib.MODEL, "--model", "-m"),
) -> None:
    """Turn a question into SQL for a SQLite file, for example: q sql "top 5 customers by spend" -d shop.db"""
    try:
        query = sqllib.generate(sqllib.schema(db), question, model)
    except (sqllib.SQLError, llm.LLMError) as err:
        console.print(f"[red]{err}[/red]")
        raise typer.Exit(1) from err
    console.print(Syntax(query, "sql", word_wrap=True))
    if not execute:
        return
    try:
        cols, rows = sqllib.run(db, query)
    except sqllib.SQLError as err:
        console.print(f"[red]{err}[/red]")
        raise typer.Exit(1) from err
    table = Table(*cols)
    for row in rows:
        table.add_row(*("" if v is None else str(v) for v in row))
    console.print(table)
    console.print(f"[dim]{len(rows)} row(s) shown; the database was opened read-only.[/dim]")
