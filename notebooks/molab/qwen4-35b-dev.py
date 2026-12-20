# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "inspect-ai==0.3.290",
#     "unsloth==2026.12.13",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Qwen4-35B-A3B - agentic Python 3.15

    `Qwen4-35B-A3B` on the agentic Python 3.15 config (CPT + SFT).

    - **Config:** `experiment/py3.15-qwen4-35b-a3b-agentic`
    - **Branch:** `mk/qwen4-config`
    """)


@app.cell
def _():
    setup_script = """
    set -eu
    source .env
    set -x
    apt-get update
    apt-get install -y git-lfs
    git lfs install
    git clone -b mk/qwen4-config https://github.com/satyrn-ai/satyrn-models.git
    cd satyrn-models
    uv pip install -e trainer/unsloth/
    uv pip install transformers==5.27.0
    uv pip install --no-deps --force-reinstall "unsloth @ git+https://github.com/unslothai/unsloth" "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo"
    uv python find 3.13 || uv python install 3.13
    uv python find 3.14 || uv python install 3.14
    uv python find 3.15 || uv python install 3.15
    hf download unsloth/Qwen4-35B-A3B
    touch /marimo/setup-done
    """
    return (setup_script,)


@app.cell
def _(setup_script):
    def run_setup_script(script):
        import subprocess
        from pathlib import Path

        script_path = Path("/tmp/setup.sh")
        script_path.write_text(script)
        proc = subprocess.Popen(["bash", str(script_path)], cwd="/marimo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait() != 0:
            raise RuntimeError(f"Setup failed ({proc.returncode})")


    run_setup_script(setup_script)


@app.cell
def _():
    import os
    import sys
    from pathlib import Path

    # Set the import path to include the trainer package
    sys.path.insert(0, "/marimo/satyrn-models/trainer/unsloth/src")

    # Change the working directory to the repo, dataset paths in configs are relative to it
    os.chdir("/marimo/satyrn-models")

    # Prepare the import path for llama.cpp's GGUF converter child process
    # PYTHONSAFEPATH=1 hides the GGUF converter's sibling `conversion` package
    os.environ["PYTHONPATH"] = f"{Path('~/.unsloth/llama.cpp').expanduser()}:{os.environ.get('PYTHONPATH', '')}"
    return (sys,)


@app.cell
def _():
    # Workaround for an inspect_ai bug: the HF provider's daemon thread (`process_batches` in
    # inspect_ai/model/_providers/hf.py) keeps its loop variable `batch` after the last eval. Each
    # item holds a `functools.partial(model.generate, ...)`, so the model never leaves the GPU.
    # Upstream fix: in `process_batches`, add `batch.clear()` after `_generate_batch(batch)`.
    # Remove this cell once inspect-ai ships that fix.
    import unsloth  # noqa: F401  # must be imported before inspect_ai's hf provider imports transformers
    from inspect_ai.model._providers import hf

    _original_generate_batch = hf._generate_batch

    def _generate_batch_and_release(batch):
        try:
            _original_generate_batch(batch)
        finally:
            batch.clear()

    hf._generate_batch = _generate_batch_and_release


@app.cell
def _(mo, sys):
    import shlex

    from satyrn.trainer.unsloth.run import main


    def run_training(command: str) -> mo.Thread:
        """Start a satyrn-unsloth command in a new thread and return the thread."""
        sys.argv = shlex.split(command)

        # Evals call anyio.run() - a fresh thread avoids clashing with marimo's own running event loop.
        thread = mo.Thread(target=main)
        thread.start()
        return thread

    return (run_training,)


@app.cell
def _(run_training):
    run_training(
        "satyrn-unsloth --config-name experiment/py3.15-qwen4-35b-a3b-agentic"
    ).join()


if __name__ == "__main__":
    app.run()
