"""Tests for DockerContainer in satyrn.dataset.utils.container."""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from satyrn.dataset.utils import container as container_module
from satyrn.dataset.utils.container import SANDBOX_LABEL_NAME, SANDBOX_RUN_IDENTIFIER, DockerContainer


def test_docker_container_starts_with_labels_env_volumes_and_stops_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(container_module.subprocess, "run", fake_run)
    monkeypatch.setattr(container_module, "gvisor_available", lambda: False)

    workspace = tmp_path / "workspace"
    container = DockerContainer(
        "satyrn-test:latest",
        workdir="/workspace/repo",
        env={"PR_COMMIT_SHA": "abc123", "DEEPSEEK_API_KEY": None},
        volumes={workspace: "/workspace"},
        memory="4g",
        cpus=2,
        pids_limit=256,
    )

    with container:
        pass

    assert len(calls) == 2
    start_cmd, stop_cmd = calls
    assert start_cmd[:5] == ["docker", "run", "--rm", "--detach", "--init"]
    assert f"{SANDBOX_LABEL_NAME}={SANDBOX_RUN_IDENTIFIER}" in start_cmd
    assert "PR_COMMIT_SHA=abc123" in start_cmd
    assert "DEEPSEEK_API_KEY" in start_cmd
    assert f"{workspace}:/workspace" in start_cmd
    assert start_cmd[-3:] == ["satyrn-test:latest", "sleep", "infinity"]
    assert stop_cmd == ["docker", "rm", "--force", container.name]


def test_docker_container_stops_on_exception_and_adds_runsc_when_gvisor_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(
        container_module.subprocess,
        "run",
        lambda command, **kwargs: calls.append(command) or subprocess.CompletedProcess(command, 0, "", ""),
    )
    monkeypatch.setattr(container_module, "gvisor_available", lambda: True)

    with pytest.raises(RuntimeError), DockerContainer("satyrn-test:latest", gvisor=True) as container:
        assert "--runtime=runsc" in calls[0]
        raise RuntimeError("boom")

    assert calls[-1] == ["docker", "rm", "--force", container.name]


def test_docker_container_exec_popen_and_copy_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_calls: list[tuple[list[str], dict[str, object]]] = []
    popen_calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        run_calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    def fake_popen(command: list[str], **kwargs: object) -> MagicMock:
        popen_calls.append((command, kwargs))
        return MagicMock()

    monkeypatch.setattr(container_module.subprocess, "run", fake_run)
    monkeypatch.setattr(container_module.subprocess, "Popen", fake_popen)

    container = DockerContainer("satyrn-test:latest")
    result = container.exec(["pytest", "tests/test_a.py"], timeout=60)
    assert result.stdout == "ok"
    assert run_calls[0][0] == ["docker", "exec", container.name, "pytest", "tests/test_a.py"]
    assert run_calls[0][1]["timeout"] == 60

    container.popen(["pi", "--mode", "rpc"])
    assert popen_calls[0][0] == ["docker", "exec", "--interactive", container.name, "pi", "--mode", "rpc"]

    dest = tmp_path / "sessions" / "out.jsonl"
    returned = container.copy_out("/tmp/pi-sessions/s.jsonl", dest)
    assert returned == dest
    assert dest.parent.is_dir()
    assert run_calls[1][0] == ["docker", "cp", f"{container.name}:/tmp/pi-sessions/s.jsonl", str(dest)]


def test_docker_container_one_shot_run_and_timeout_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(command, 20)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(container_module.subprocess, "run", fake_run)
    monkeypatch.setattr(container_module, "gvisor_available", lambda: False)

    container = DockerContainer("satyrn-test:latest", workdir="/tmp")
    with pytest.raises(subprocess.TimeoutExpired):
        container.run(["python3", "-c", "while True: pass"], timeout=20, combine_output=True)

    assert calls[0][:3] == ["docker", "run", "--rm"]
    assert "--detach" not in calls[0]
    assert calls[0][-3:] == ["python3", "-c", "while True: pass"]
    assert calls[1] == ["docker", "rm", "--force", container.name]
