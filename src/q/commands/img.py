"""`q img`: make an image on your own GPU with SD-Turbo."""

from pathlib import Path

import typer
from rich.console import Console

from q import img as imglib

console = Console()


def img(
    prompt: str = typer.Argument(..., help="What to draw."),
    out: Path | None = typer.Option(
        None, "--out", "-o", help="PNG file to write (default: from the prompt)."
    ),
    size: int = typer.Option(512, "--size", "-s", help="Width and height in pixels."),
    steps: int = typer.Option(1, "--steps", help="Denoising steps; SD-Turbo is made for 1."),
    seed: int | None = typer.Option(None, "--seed", help="Fix the seed to get the same image again."),
) -> None:
    """Make an image from a prompt, for example: q img "a fox in the snow, watercolour" """
    try:
        with console.status("Loading SD-Turbo..."):
            gen = imglib.Generator()
        image = gen.make(prompt, size=size, steps=steps, seed=seed)
    except imglib.ImageError as err:
        console.print(f"[red]{err}[/red]")
        raise typer.Exit(1) from err
    path = out or imglib.default_output(prompt, Path.cwd())
    image.save(path)
    console.print(
        f"Saved [bold]{path}[/bold] ({size}x{size}, {steps} step) in {gen.timing.last_s:.2f} s "
        f"[dim](model load {gen.timing.load_s:.1f} s on {gen.device})[/dim]"
    )
