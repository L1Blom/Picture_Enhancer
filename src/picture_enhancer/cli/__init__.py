"""CLI entry point (Click)."""

import click

from .commands import analyze_cmd, gallery_cmd, process_cmd, report_cmd, web_cmd


@click.group()
@click.version_option()
def main() -> None:
    """Picture Enhancer — AI-powered photo analysis, enhancement, and metadata embedding."""


main.add_command(analyze_cmd)
main.add_command(process_cmd)
main.add_command(report_cmd)
main.add_command(gallery_cmd)
main.add_command(web_cmd)
