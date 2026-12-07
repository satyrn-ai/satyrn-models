"""Detached Docker container context manager."""

import subprocess
from pathlib import Path
from typing import Self
from uuid import uuid4

from satyrn.dataset.utils.sandbox import SANDBOX_LABEL_NAME, SANDBOX_RUN_IDENTIFIER, gvisor_available


class DockerContainer:
    """A detached Docker container cleaned up on exit."""

    def __init__(
        self,
        image: str,
        *,
        workdir: str = "/workspace",
        env: dict[str, str | None] | None = None,
        volumes: dict[Path, str] | None = None,
        memory: str = "512m",
        cpus: float = 0.75,
        pids_limit: int = 100,
        gvisor: bool = False,
        extra_args: list[str] | None = None,
    ) -> None:
        self.image = image
        self.name = f"{SANDBOX_LABEL_NAME}-{uuid4().hex[:12]}"
        self.workdir = workdir
        self.env = env or {}
        self.volumes = volumes or {}
        self.memory = memory
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.gvisor = gvisor
        self.extra_args = extra_args or []

    def __enter__(self) -> Self:
        command = [
            "docker",
            "run",
            "--detach",
            "--rm",
            "--init",
            "--log-opt",
            "max-size=10m",
            "--memory",
            self.memory,
            "--cpus",
            str(self.cpus),
            "--pids-limit",
            str(self.pids_limit),
            "--security-opt=no-new-privileges",
            "--label",
            f"{SANDBOX_LABEL_NAME}={SANDBOX_RUN_IDENTIFIER}",
            "--name",
            self.name,
            "--workdir",
            self.workdir,
        ]
        if self.gvisor and gvisor_available():
            command.append("--runtime=runsc")
        for key, value in self.env.items():
            # None passes the variable through from the host without exposing secrets in argv
            env_arg = key if value is None else f"{key}={value}"
            command += ["--env", env_arg]
        for host_path, mount in self.volumes.items():
            command += ["--volume", f"{host_path}:{mount}"]
        command += [*self.extra_args, self.image, "sleep", "infinity"]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def stop(self) -> None:
        """Force-remove the container."""
        subprocess.run(["docker", "rm", "--force", self.name], capture_output=True)

    def exec(
        self, command: list[str], timeout: int | None = None, check: bool = False
    ) -> subprocess.CompletedProcess[str]:
        """Run command inside the container and return the completed process."""
        return subprocess.run(
            ["docker", "exec", self.name, *command],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=check,
        )

    def popen(self, command: list[str]) -> subprocess.Popen[str]:
        """Start an interactive command inside the container with piped stdin and stdout."""
        return subprocess.Popen(
            ["docker", "exec", "--interactive", self.name, *command],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def copy_out(self, container_path: str, destination_path: Path) -> Path:
        """Copy container_path out of the container to destination_path."""
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["docker", "cp", f"{self.name}:{container_path}", str(destination_path)], check=True)
        return destination_path
