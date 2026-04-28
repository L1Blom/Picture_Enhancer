"""CLI commands: analyze, process, report, gallery.

Each command is a Click group-level sub-command registered on ``main``.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click

from ..config import get_settings
from ..config.defaults import DEFAULT_SUPPORTED_FORMATS
from ..pipeline import build_pipeline

logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _iter_images(directory: Path) -> list[Path]:
    """Return sorted image files in *directory* matching supported formats."""
    files: list[Path] = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in DEFAULT_SUPPORTED_FORMATS:
            files.append(path)
    return files


def _resolve_output_dir(explicit: Path | None, input_path: Path, settings: object) -> Path:
    """Return the output directory to use for *input_path*.

    Priority:
    1. Explicit ``-o`` / ``--output`` argument.
    2. ``settings.output.relative_to_input=true``:  derive a sibling directory
       next to the *album* folder:  ``input_album.parent / sibling_dir / album_name``.
       Works for both a single image (``input_path.parent`` is the album) and a
       batch directory (``input_path`` is the album).
    3. ``settings.output.directory`` (default ``./output``).
    """
    if explicit is not None:
        return explicit
    cfg = settings.output  # type: ignore[attr-defined]
    if cfg.relative_to_input:
        album = input_path if input_path.is_dir() else input_path.parent
        return album.parent / cfg.sibling_dir / album.name
    return cfg.directory


def _run_pipeline(
    image_path: Path,
    output_dir: Path,
    description_path: Path | None = None,
) -> bool:
    """Run the full pipeline for a single image.  Returns ``True`` on success."""
    settings = get_settings()
    pipeline = build_pipeline(settings, description_path=description_path)
    context = pipeline.run(image_path, output_dir)
    return context.success


# ── analyze ───────────────────────────────────────────────────────────────────

@click.command("analyze")
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o", "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory (default: ./output).",
)
@click.option(
    "--description",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to a description.txt file to inject into the analysis prompt.",
)
@click.option(
    "--batch",
    is_flag=True,
    default=False,
    help="Treat PATH as a directory and process all images inside it.",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    default=False,
)
def analyze_cmd(
    path: Path,
    output: Path | None,
    description: Path | None,
    batch: bool,
    verbose: bool,
) -> None:
    """Analyze one image or a batch directory with AI vision."""
    if verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)

    settings = get_settings()
    output_dir = _resolve_output_dir(output, path, settings)

    if batch or path.is_dir():
        images = _iter_images(path)
        if not images:
            click.echo(f"No supported images found in: {path}", err=True)
            sys.exit(1)
        click.echo(f"Processing {len(images)} image(s) in {path}")
        failures = 0
        for img in images:
            click.echo(f"  → {img.name} … ", nl=False)
            ok = _run_pipeline(img, output_dir, description_path=description)
            click.echo("done" if ok else "FAILED")
            if not ok:
                failures += 1
        if failures:
            click.echo(f"\n{failures} image(s) failed.", err=True)
            sys.exit(1)
    else:
        if not path.is_file():
            click.echo(f"Not a file: {path}", err=True)
            sys.exit(1)
        click.echo(f"Analyzing {path.name} … ", nl=False)
        ok = _run_pipeline(path, output_dir, description_path=description)
        click.echo("done" if ok else "FAILED")
        if not ok:
            sys.exit(1)


# ── process ───────────────────────────────────────────────────────────────────

@click.command("process")
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o", "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory (default: ./output).",
)
@click.option(
    "--description",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to a description.txt to inject into the prompt.",
)
@click.option(
    "--no-enhance",
    is_flag=True,
    default=False,
    help="Skip image enhancement step.",
)
@click.option(
    "--no-restore",
    is_flag=True,
    default=False,
    help="Skip slide restoration step.",
)
@click.option(
    "--no-metadata",
    is_flag=True,
    default=False,
    help="Skip EXIF/XMP metadata writing.",
)
@click.option(
    "--batch",
    is_flag=True,
    default=False,
    help="Treat PATH as a directory and process all images inside it.",
)
@click.option("--verbose", "-v", is_flag=True, default=False)
def process_cmd(
    path: Path,
    output: Path | None,
    description: Path | None,
    no_enhance: bool,
    no_restore: bool,
    no_metadata: bool,
    batch: bool,
    verbose: bool,
) -> None:
    """Analyze, enhance, restore, and write metadata in one step.

    Uses all steps enabled in the current settings unless individual steps are
    suppressed via --no-* flags.
    """
    if verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)

    settings = get_settings()

    # Override settings based on flags
    if no_enhance:
        settings.enhancement.enabled = False
    if no_restore:
        settings.slide_restoration.enabled = False
    if no_metadata:
        settings.metadata.write_exif = False
        settings.metadata.write_xmp = False

    output_dir = _resolve_output_dir(output, path, settings)
    pipeline = build_pipeline(settings, description_path=description)

    def _run_one(img: Path) -> bool:
        click.echo(f"  → {img.name} … ", nl=False)
        ctx = pipeline.run(img, output_dir)
        click.echo("done" if ctx.success else "FAILED")
        return ctx.success

    if batch or path.is_dir():
        images = _iter_images(path)
        if not images:
            click.echo(f"No supported images found in: {path}", err=True)
            sys.exit(1)
        click.echo(f"Processing {len(images)} image(s) in {path}")
        failures = sum(0 if _run_one(img) else 1 for img in images)
        if failures:
            click.echo(f"\n{failures} image(s) failed.", err=True)
            sys.exit(1)
    else:
        ok = _run_one(path)
        if not ok:
            sys.exit(1)


# ── report ────────────────────────────────────────────────────────────────────

@click.command("report")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "-o", "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output path for the markdown report.",
)
def report_cmd(directory: Path, output: Path | None) -> None:
    """Generate a markdown analysis report from a processed output directory."""
    from ..reporting import ReportGenerator

    settings = get_settings()
    report_path = output or (directory / settings.report.report_filename)

    gen = ReportGenerator(
        thumbnail_size=settings.output.thumbnail_size,
        thumbnails_subdir=settings.output.thumbnails_dir,
        thumbnail_quality=settings.output.thumbnail_quality,
    )
    gen.generate_report(directory, report_path=report_path)
    click.echo(f"Report saved to {report_path}")


# ── gallery ───────────────────────────────────────────────────────────────────

@click.command("gallery")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "-o", "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output path for the gallery markdown file.",
)
def gallery_cmd(directory: Path, output: Path | None) -> None:
    """Generate a gallery table with thumbnails from a processed output directory."""
    from ..reporting import ReportGenerator

    settings = get_settings()
    report_path = output or (directory / settings.report.gallery_filename)

    gen = ReportGenerator(
        thumbnail_size=settings.output.thumbnail_size,
        thumbnails_subdir=settings.output.thumbnails_dir,
        thumbnail_quality=settings.output.thumbnail_quality,
    )
    gen.generate_gallery(directory, report_path=report_path)
    click.echo(f"Gallery saved to {report_path}")


# ── web ───────────────────────────────────────────────────────────────────────

@click.command("web")
@click.argument("photos_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--host", default=None, help="Host to bind (default: settings.web.host).")
@click.option("--port", default=None, type=int, help="Port (default: settings.web.port).")
@click.option("--debug", is_flag=True, default=False, help="Enable Flask debug mode.")
def web_cmd(
    photos_dir: Path,
    host: str | None,
    port: int | None,
    debug: bool,
) -> None:
    """Start the description editor web UI for a photos directory."""
    from ..web import create_app

    settings = get_settings()
    app = create_app(
        photos_dir=photos_dir,
        thumbnail_size=settings.web.thumbnail_size,
        thumbnail_format=settings.web.thumbnail_format,
    )

    _host = host or settings.web.host
    _port = port or settings.web.port
    click.echo(f"Starting description editor at http://{_host}:{_port}")
    app.run(host=_host, port=_port, debug=debug or settings.web.debug)

