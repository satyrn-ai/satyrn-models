from types import SimpleNamespace

from satyrn.trainer.unsloth.eval.score import eval_scores


def make_log(task_name: str, scorers: dict[str, dict[str, float]] | None) -> SimpleNamespace:
    """Build a minimal eval log from a {scorer_name: {metric_name: value}} mapping."""
    eval_info = SimpleNamespace(task_display_name=task_name)
    if scorers is None:
        return SimpleNamespace(eval=eval_info, results=None)
    entries = [
        SimpleNamespace(
            name=scorer_name,
            metrics={metric_name: SimpleNamespace(value=value) for metric_name, value in metrics.items()},
        )
        for scorer_name, metrics in scorers.items()
    ]
    return SimpleNamespace(eval=eval_info, results=SimpleNamespace(scores=entries))


def test_eval_scores_reads_verify_accuracy():
    log = make_log("humaneval", {"verify": {"accuracy": 0.75, "stderr": 0.03}})
    assert eval_scores(log) == {"humaneval": 0.75}


def test_eval_scores_reads_clean_mean_for_agent_eval():
    log = make_log("agent_eval", {"clean": {"mean": 0.25}, "solved": {"mean": 0.5}})
    assert eval_scores(log) == {"agent_eval": 0.25}


def test_eval_scores_returns_empty_when_unrecognized_or_missing():
    assert eval_scores(make_log("humaneval", None)) == {}
    assert eval_scores(make_log("other", {"unknown": {"mean": 1.0}})) == {}
