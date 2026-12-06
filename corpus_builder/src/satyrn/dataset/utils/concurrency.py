"""Helpers for running work in parallel."""

import math
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm


def split_workers(worker_count: int) -> tuple[int, int]:
    """Split worker_count into a near-square (rows, cols) grid, rows * cols <= worker_count."""
    rows = math.isqrt(worker_count)
    return rows, worker_count // rows


def run_parallel[Item, Result](
    items: Iterable[Item],
    work: Callable[[Item], Result],
    workers: int,
) -> Iterator[tuple[Item, Result]]:
    """Yield (item, result) as each work(item) finishes, with a progress bar."""
    item_list = list(items)
    if workers == 1:
        for item in tqdm(item_list):
            yield item, work(item)
        return

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(work, item): item for item in item_list}
        for future in tqdm(as_completed(futures), total=len(item_list)):
            yield futures[future], future.result()
