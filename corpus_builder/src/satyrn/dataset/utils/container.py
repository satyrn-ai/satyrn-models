"""Docker container lifecycle, image building, and cleanup helpers."""

import logging
import shutil
import subprocess
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Self
from uuid import uuid4

logger = logging.getLogger(__name__)

SANDBOX_LABEL_NAME = "satyrn-sandbox"
SANDBOX_RUN_IDENTIFIER = uuid4().hex


@lru_cache
def docker_available() -> bool:
    """Return True if Docker is available and running."""
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


@lru_cache
def gvisor_available() -> bool:
    """Return True if runsc is registered with Docker."""
    result = subprocess.run(
        ["docker", "info", "--format", "{{range .Runtimes}}{{.Path}}\n{{end}}"], capture_output=True, text=True
    )
    return result.returncode == 0 and "runsc" in result.stdout


@lru_cache
def get_python_docker_image(python_version: str) -> str:
    """Return the full upstream Python image for python_version."""
    tag = python_version
    if tag_exists_on_docker_hub(tag):
        return f"python:{tag}"

    rc_tag = f"{python_version}-rc"
    if tag_exists_on_docker_hub(rc_tag):
        return f"python:{rc_tag}"

    raise ValueError(f"No Docker image found for Python {python_version} (tried {tag} and {rc_tag})")


@lru_cache
def tag_exists_on_docker_hub(tag: str) -> bool:
    """Return True if library/python:tag exists on Docker Hub."""
    try:
        urllib.request.urlopen(f"https://hub.docker.com/v2/repositories/library/python/tags/{tag}")
        return True
    except urllib.request.HTTPError as error:
        if error.code == 404:
            return False
        raise


def docker_image_exists(image: str) -> bool:
    """Return whether the image exists locally."""
    result = subprocess.run(["docker", "image", "inspect", image], capture_output=True)
    return result.returncode == 0


def build_docker_image(
    image: str,
    dockerfile: Path,
    *,
    context: Path | None = None,
    build_args: dict[str, str] | None = None,
) -> str:
    """Build the image if needed and return its image reference."""
    if docker_image_exists(image):
        return image

    build_context = context if context is not None else dockerfile.parent
    command = ["docker", "build", "--tag", image, "--file", str(dockerfile)]
    for name, value in (build_args or {}).items():
        command.extend(["--build-arg", f"{name}={value}"])
    command.append(str(build_context))
    subprocess.run(command, check=True)
    return image


def build_python_image(image: str, dockerfile: Path, python_version: str) -> str:
    """Build an image based on the requested Python version if needed."""
    if docker_image_exists(image):
        return image

    python_image = get_python_docker_image(python_version)
    python_image_tag = python_image.removeprefix("python:")
    return build_docker_image(image, dockerfile, build_args={"PYTHON_IMAGE_TAG": python_image_tag})


def remove_leftover_containers() -> int:
    """Remove containers this process left running. Return how many were removed."""
    listing = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={SANDBOX_LABEL_NAME}={SANDBOX_RUN_IDENTIFIER}"],
        capture_output=True,
        text=True,
    )
    container_ids = listing.stdout.split()
    if container_ids:
        subprocess.run(["docker", "rm", "--force", *container_ids], capture_output=True)
    return len(container_ids)


@contextmanager
def container_cleanup() -> Iterator[None]:
    """Remove leftover containers on exit."""
    try:
        yield
    finally:
        removed_count = remove_leftover_containers()
        if removed_count:
            logger.info("Removed %d leftover sandbox containers", removed_count)


class DockerContainer:
    """A Docker container."""

    def __init__(
        self,
        image: str,
        *,
        name_prefix: str = SANDBOX_LABEL_NAME,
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
        self.name = f"{name_prefix}-{uuid4().hex[:12]}"
        self.workdir = workdir
        self.env = env or {}
        self.volumes = volumes or {}
        self.memory = memory
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.gvisor = gvisor
        self.extra_args = extra_args or []

    def run_args(self, *flags: str) -> list[str]:
        """Return the docker run command prefix."""
        command = [
            "docker",
            "run",
            "--rm",
            *flags,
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
        if self.gvisor:
            command.append("--runtime=runsc")
        for key, value in self.env.items():
            # None passes the variable through from the host
            env_arg = key if value is None else f"{key}={value}"
            command += ["--env", env_arg]
        for host_path, mount in self.volumes.items():
            command += ["--volume", f"{host_path}:{mount}"]
        command += [*self.extra_args, self.image]
        return command

    def run(self, command: list[str], timeout: int | None = None) -> subprocess.CompletedProcess[str]:
        """Run command once in a new container."""
        full_command = self.run_args() + command
        try:
            return subprocess.run(
                full_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            self.stop()
            raise

    def start(self) -> Self:
        """Start the detached container and return self."""
        command = [*self.run_args("--detach", "--init"), "sleep", "infinity"]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        return self

    def __enter__(self) -> Self:
        return self.start()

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
