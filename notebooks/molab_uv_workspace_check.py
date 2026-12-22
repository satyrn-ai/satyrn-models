import marimo

__generated_with = "0.17.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import shlex
    import subprocess
    from pathlib import Path

    import marimo as mo
    from dotenv import load_dotenv

    return Path, load_dotenv, mo, os, shlex, subprocess


@app.cell
def _(mo):
    mo.md(r"""
    # Test the uv workspace install on Molab (issue #9)

    This notebook checks that `uv sync --locked` gives a working training environment on Molab.
    It clones the branch, installs from `uv.lock`, checks the GPU stack imports,
    and runs short training jobs.

    **Before you start**

    1. Choose the GPU under *Configure Resources*.
    2. Upload your `.env` (copied from `.env.example`) next to this notebook.

    Cheap steps run on their own. Steps that download or train wait for their button.
    """)
    return


@app.cell
def _(mo):
    repo_url = mo.ui.text(
        value="https://github.com/aeroaks/satyrn-models.git",
        label="Repository",
        full_width=True,
    )
    branch = mo.ui.text(value="issue-9-uv-workspace", label="Branch")
    mo.vstack([repo_url, branch])
    return branch, repo_url


@app.cell
def _(os, subprocess):
    # A separate folder name, so a clone of this repo next to the notebook is never deleted.
    WORKDIR = os.path.abspath("satyrn-models-uv-test")

    def run(cmd, cwd=None, env=None):
        """Run a shell command, stream its output, and return it. Raise on failure."""
        print(f"$ {cmd}", flush=True)
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=cwd,
            env={**os.environ, **(env or {})},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        lines = []
        for line in proc.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        if proc.wait() != 0:
            raise RuntimeError(f"Command failed ({proc.returncode}): {cmd}")
        return "".join(lines)

    return WORKDIR, run


@app.cell
def _(load_dotenv, mo, os):
    load_dotenv(".env")
    _required = ["HF_TOKEN", "HF_USERNAME"]
    _optional = ["MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"]
    _missing = [k for k in _required if not os.environ.get(k)]
    _missing_opt = [k for k in _optional if not os.environ.get(k)]
    if _missing:
        _text = f"**Missing in `.env`:** {', '.join(_missing)}. Training will fail without them."
        _kind = "danger"
    elif _missing_opt:
        _text = f"Secrets loaded. Not set (MLflow logging needs them): {', '.join(_missing_opt)}"
        _kind = "warn"
    else:
        _text, _kind = "Secrets loaded from `.env`.", "success"
    mo.callout(mo.md(_text), kind=_kind)
    return


@app.cell
def _(mo, run):
    env_info = run(
        "python3 --version; uv --version; uname -sm; "
        "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader "
        "|| echo 'nvidia-smi: no GPU found'"
    )
    mo.md(f"## 1. Environment\n\n```\n{env_info}```")
    return (env_info,)


@app.cell
def _(mo):
    install_button = mo.ui.run_button(label="Clone and install from uv.lock")
    mo.vstack([mo.md("## 2. Clone and install"), install_button])
    return (install_button,)


@app.cell
def _(WORKDIR, branch, install_button, mo, repo_url, run, shlex):
    mo.stop(not install_button.value, mo.md("Press the button to clone and install."))
    run("apt-get update -qq && apt-get install -y -qq git-lfs && git lfs install")
    run(f"rm -rf {shlex.quote(WORKDIR)}")
    run(f"git clone -b {shlex.quote(branch.value)} {shlex.quote(repo_url.value)} {shlex.quote(WORKDIR)}")
    commit = run("git log -1 --format='%h %s'", cwd=WORKDIR).strip()
    run("uv python install 3.13 3.14 3.15")
    # --check fails if uv.lock is stale; --locked installs exactly what it pins.
    run("uv lock --check && uv sync --locked", cwd=WORKDIR)
    mo.callout(mo.md(f"Installed `{commit}` from `uv.lock`."), kind="success")
    return (commit,)


@app.cell
def _(Path, WORKDIR, commit, mo, run):
    _script = (
        "import torch, unsloth, transformers, trl, xformers, mslk\n"
        "gpu = torch.cuda.is_available()\n"
        "print('torch', torch.__version__, '| cuda build', torch.version.cuda, '| gpu', gpu,"
        " '|', torch.cuda.get_device_name(0) if gpu else '-')\n"
        "print('unsloth', unsloth.__version__, '| transformers', transformers.__version__,"
        " '| trl', trl.__version__, '| xformers', xformers.__version__)\n"
        "assert gpu, 'torch cannot see the GPU'\n"
    )
    _path = Path(WORKDIR) / ".import_check.py"
    _path.write_text(_script)
    versions = run(f"uv run --no-sync python {_path}", cwd=WORKDIR)
    mo.vstack(
        [
            mo.md("## 3. Import check on the GPU"),
            mo.callout(mo.md(f"Commit `{commit}`\n\n```\n{versions}```"), kind="success"),
        ]
    )
    return (versions,)


@app.cell
def _(mo, versions):
    _ = versions  # run only after the import check passed
    smoke_model = mo.ui.dropdown(
        options=["qwen3.8-27b", "mellum2.1-12b-a2.5b"],
        value="qwen3.8-27b",
        label="Model",
    )
    smoke_button = mo.ui.run_button(label="Start 5-step run")
    mo.vstack(
        [
            mo.md(
                "## 4. Short training run\n\n"
                "Each stage trains 5 steps. It passes when every stage finishes its steps "
                "and evaluation starts; you can interrupt the cell after that. "
                "Run it once per model."
            ),
            mo.hstack([smoke_model, smoke_button], justify="start"),
        ]
    )
    return smoke_button, smoke_model


@app.cell
def _(WORKDIR, mo, run, shlex, smoke_button, smoke_model):
    mo.stop(not smoke_button.value, mo.md("Pick a model and press the button."))
    # Mellum runs out of GPU memory with Unsloth 2026.11.5 unless this is set.
    _env = {"UNSLOTH_BLOCK_MOE": "outside"} if smoke_model.value.startswith("mellum") else {}
    run(
        "uv run --no-sync satyrn-unsloth --config-name experiment/py3.15 "
        f"model={shlex.quote(smoke_model.value)} max_steps=5 pre_model_eval=false "
        f"run_name=deps-debug-{shlex.quote(smoke_model.value)}",
        cwd=WORKDIR,
        env=_env,
    )
    mo.callout(mo.md(f"`{smoke_model.value}` 5-step run finished."), kind="success")
    return


@app.cell
def _(mo, versions):
    _ = versions
    full_experiment = mo.ui.dropdown(
        options=["py3.15-qwen3.8-27b", "py3.15-mellum2.1-12b-a2.5b"],
        value="py3.15-qwen3.8-27b",
        label="Experiment",
    )
    full_overrides = mo.ui.text(value="", label="Extra Hydra overrides", full_width=True)
    full_button = mo.ui.run_button(label="Start full run")
    mo.vstack(
        [
            mo.md(
                "## 5. Full run (compare with PR #86)\n\n"
                "| Model | HumanEval | PythonEval | Time |\n|---|---|---|---|\n"
                "| Qwen3.8-27B | 88.4% | 70.7% | 4:28 |\n"
                "| Mellum2.1 | 78.7% | 40.4% | 1:45 |\n\n"
                "Results within a couple of points mean the locked install trains the same."
            ),
            full_experiment,
            full_overrides,
            full_button,
        ]
    )
    return full_button, full_experiment, full_overrides


@app.cell
def _(WORKDIR, full_button, full_experiment, full_overrides, mo, run, shlex):
    mo.stop(not full_button.value, mo.md("Press the button to start the full run."))
    _env = {"UNSLOTH_BLOCK_MOE": "outside"} if "mellum" in full_experiment.value else {}
    run(
        f"uv run --no-sync satyrn-unsloth --config-name experiment/{shlex.quote(full_experiment.value)} "
        f"run_name=uv-workspace-{shlex.quote(full_experiment.value)} {full_overrides.value}",
        cwd=WORKDIR,
        env=_env,
    )
    mo.callout(mo.md("Full run finished. Check the eval results in MLflow."), kind="success")
    return


@app.cell
def _(commit, env_info, mo, versions):
    mo.md(
        "## 6. Report for the issue\n\n"
        "Copy this into issue #9, then add pass/fail for each run and the MLflow links.\n\n"
        "```\n"
        f"Molab test of {commit}\n\n{env_info}\n{versions}"
        "```"
    )
    return


if __name__ == "__main__":
    app.run()
