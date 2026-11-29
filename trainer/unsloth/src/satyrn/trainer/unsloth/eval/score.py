"""Combined eval scores."""

from collections.abc import Mapping

from inspect_ai.log import EvalLog


def eval_scores(log: EvalLog) -> dict[str, float]:
    """Return the headline score from log as a {task_name: value} dict."""
    scorers_by_name = {entry.name: entry for entry in log.results.scores} if log.results else {}
    if "verify" in scorers_by_name:
        return {log.eval.task_display_name: scorers_by_name["verify"].metrics["accuracy"].value}
    if "clean" in scorers_by_name:
        return {log.eval.task_display_name: scorers_by_name["clean"].metrics["mean"].value}
    return {}


def satyrn_models_score(scores: Mapping[str, float]) -> float | None:
    """Return the weighted average of the eval scores, or None when required evals are missing."""
    if {"python_eval", "agent_eval", "humaneval"} <= scores.keys():
        return (2 * scores["python_eval"] + 2 * scores["agent_eval"] + scores["humaneval"]) / 5
    if {"python_eval", "humaneval"} <= scores.keys():
        return (2 * scores["python_eval"] + scores["humaneval"]) / 3
    return None
