"""Run functions in spawned child processes with log capture and MLflow tracking."""

from __future__ import annotations

import functools
import multiprocessing
import sys
import traceback
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from typing import Any

import cloudpickle
import mlflow

from satyrn.trainer.unsloth.config import ExperimentConfig
from satyrn.trainer.unsloth.log_capture import tee_output


def invoke_pickled(payload: bytes) -> Any:
    """Deserialize and call a cloudpickled zero-arg callable in the child process."""
    try:
        return cloudpickle.loads(payload)()
    except Exception:
        traceback.print_exc()
        raise


def subprocess_run[**Parameters, ReturnValue](
    function: Callable[Parameters, ReturnValue],
) -> Callable[Parameters, ReturnValue]:
    """Run function in a spawned process so its GPU memory is freed on exit."""

    @functools.wraps(function)
    def wrapper(*args: Parameters.args, **kwargs: Parameters.kwargs) -> ReturnValue:
        sys.stdout.flush()
        sys.stderr.flush()
        call = functools.partial(function, *args, **kwargs)
        payload = cloudpickle.dumps(call)
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=1, mp_context=context) as executor:
            return executor.submit(invoke_pickled, payload).result()

    return wrapper


@contextmanager
def run_context(config: ExperimentConfig, run_id: str) -> Iterator[None]:
    """Capture child output in run.log, configure logging, and attach to the MLflow run."""
    with tee_output(config.output_dir / "run.log"):
        mlflow.enable_system_metrics_logging()
        mlflow.set_tracking_uri(config.mlflow.tracking_uri)
        mlflow.set_experiment(config.mlflow.experiment_name)
        mlflow.start_run(run_id=run_id, log_system_metrics=False)
        try:
            yield
        finally:
            mlflow.end_run(mlflow.get_run(run_id).info.status)
