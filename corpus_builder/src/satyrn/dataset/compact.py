"""Compact long SFT dataset rows using Pi's session compaction."""

import json
import logging
from pathlib import Path

import click

from satyrn.dataset.harness.pi.harness import PiHarness, build_pi_image
from satyrn.dataset.harness.pi.session import from_pi_payload, to_pi_session
from satyrn.dataset.utils.concurrency import run_parallel
from satyrn.dataset.utils.container import container_cleanup
from satyrn.dataset.utils.dataset_io import (
    DatasetOutput,
    output_options,
    read_jsonl_file,
    stable_hash,
)
from satyrn.dataset.utils.generation import SftRow
from satyrn.dataset.utils.preview import print_dataset_line

logger = logging.getLogger(__name__)


def compact_line(row: SftRow, agent_model: str, keep_recent_tokens: int) -> SftRow | None:
    """Compact one SFT dataset row using Pi, or return None on failure."""
    session = to_pi_session(row)
    settings = {"compaction": {"keepRecentTokens": keep_recent_tokens}}
    harness = PiHarness(agent_model, settings=settings)
    try:
        harness.load_session(session)
        harness.compact()
        payload = json.loads(harness.render_session())
        compacted = from_pi_payload(payload)
    except RuntimeError as error:
        if "Nothing to compact" in str(error):
            logger.info("Session already fits within budget; keeping row unchanged")
            return row
        logger.warning("Compaction failed: %s", error)
        return None
    except ValueError as error:
        logger.warning("Compaction failed: %s", error)
        return None
    finally:
        harness.stop()

    merged: SftRow = {**row, **compacted}
    return merged


@click.command("sft-compact")
@click.option(
    "-i",
    "--input-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to the JSONL file of SFT rows to compact.",
)
@output_options
@click.option("--target-length", required=True, type=click.IntRange(min=1), help="Target maximum token length.")
@click.option(
    "--margin", default=0, show_default=True, type=click.IntRange(min=0), help="Token margin reserved below target."
)
@click.option(
    "--agent-model", default="deepseek/deepseek-flash", show_default=True, help="Pi model used for compaction."
)
@click.option("--preview", is_flag=True, default=False, help="Print each dataset line after it is saved.")
@click.option(
    "--workers", default=1, show_default=True, type=click.IntRange(min=1), help="Number of rows to compact in parallel."
)
@click.option("--limit", default=None, type=click.IntRange(min=1), help="Compact only the first N rows.")
def main(
    input_path: Path,
    output_path: Path,
    target_length: int,
    margin: int,
    agent_model: str,
    preview: bool,
    workers: int,
    limit: int | None,
) -> None:
    """Compact SFT dataset rows using Pi session compaction."""
    keep_recent_tokens = target_length - margin
    if keep_recent_tokens <= 0:
        raise click.BadParameter("--margin must be smaller than --target-length", param_hint="--margin")

    build_pi_image()
    output = DatasetOutput(output_path)
    skip_ids = output.skip_ids()

    pending_rows: list[tuple[str, SftRow]] = []
    for raw_row in read_jsonl_file(input_path):
        row_id = stable_hash(json.dumps(raw_row, sort_keys=True))
        if row_id not in skip_ids:
            pending_rows.append((row_id, raw_row))

    if limit is not None:
        pending_rows = pending_rows[:limit]
    logger.info("Loaded %d rows to compact", len(pending_rows))

    def process_item(item: tuple[str, SftRow]) -> SftRow | None:
        _, row = item
        return compact_line(row, agent_model, keep_recent_tokens)

    with container_cleanup():
        try:
            for (row_id, _), compacted_row in run_parallel(pending_rows, process_item, workers):
                output.write(row_id, compacted_row)
                if preview and compacted_row is not None:
                    print_dataset_line(compacted_row)
        except KeyboardInterrupt:
            logger.warning("Interrupted by user, stopping.")


if __name__ == "__main__":
    main()
