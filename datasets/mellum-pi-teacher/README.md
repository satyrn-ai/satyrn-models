# Mellum teacher trajectories in Pi

- **Source:** [andrevanzuydam/mellum-worker](https://github.com/andrevanzuydam/mellum-worker), teacher batch
  `runs/2026-11-28-teacher-v2`: Mellum 2.1 (served with vLLM) solving coding tasks in the Pi coding agent, with
  the remedies `baseline-worker`, `context/trim-tool-output`, `context/narrow-tools` and `prompt/think-briefly`.
  Exported by `learn/finetune/r1d/agentic_export.py`; build notes in
  [`data_agentic_teacher_v2/SOURCE.md`](https://github.com/andrevanzuydam/mellum-worker/blob/main/learn/finetune/r1d/data_agentic_teacher_v2/SOURCE.md).
- **Derived file:** `sft-agentic.jsonl`: 30 whole trajectories over 17 tasks (27 rows from the mellum-worker
  `tools-train` tasks, 3 from Satyrn training tasks). No eval suites.
- **Gates:** each run passed its hidden tests and its quality checks (ruff, complexity): 46 of 126 runs. The 16
  passing runs with a call whose JSON did not parse were left out whole, so no row teaches a broken call.
- **As recorded:** tool results are as the model was served them, already trimmed by `context/trim-tool-output`.
  The run's workspace path is written as `/workspace`. Tools are Pi's `read`, `bash`, `edit` and `write`.
- **Metadata:** `suite`, `run`, `teacher`, `tests_passed`, `quality_ok`.
