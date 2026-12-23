import logging
from datetime import datetime
from pathlib import Path

import click
from rich.logging import RichHandler

from satyrn.dataset import agentic_sft, cpt, ideas, rl, sft
from satyrn.dataset.inputs import cli_collect_doc_changes, cli_download_inputs
from satyrn.dataset.library_sft import generate as library_sft
from satyrn.dataset.pr_sft import generate as pr_sft
from satyrn.dataset.viewer import app as viewer

handler = RichHandler(show_time=False, show_path=False)
logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[handler])

werkzeug_logger = logging.getLogger("werkzeug")
werkzeug_logger.addHandler(logging.StreamHandler())
werkzeug_logger.propagate = False


def start_run_log(command_name: str) -> None:
    """Write the run's log messages to results/<timestamp>-corpus-builder-<command>/run.log."""
    run_directory = Path("results", f"{datetime.now():%Y%m%d-%H%M}-corpus-builder-{command_name}")
    run_directory.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(run_directory / "run.log")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logging.getLogger().addHandler(file_handler)


@click.group("satyrn-dataset")
@click.pass_context
def cli(ctx: click.Context) -> None:
    """Satyrn dataset generation tools."""
    if ctx.invoked_subcommand in ("sft", "rl", "agentic-sft", "pr-sft", "library-sft"):
        start_run_log(ctx.invoked_subcommand)


cli.add_command(cpt.main)
cli.add_command(sft.main)
cli.add_command(rl.main)
cli.add_command(agentic_sft.main)
cli.add_command(pr_sft.main)
cli.add_command(library_sft.main)
cli.add_command(ideas.main)
cli.add_command(cli_download_inputs.main)
cli.add_command(cli_collect_doc_changes.main)
cli.add_command(viewer.main)
