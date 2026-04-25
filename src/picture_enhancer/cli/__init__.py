"""CLI entry point (Click)."""

import click


@click.group()
@click.version_option()
def main() -> None:
    """Picture Enhancer — AI-powered photo analysis, enhancement, and metadata embedding."""


# Sub-commands are registered by each domain module via main.add_command()
