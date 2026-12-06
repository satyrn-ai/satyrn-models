"""Run Python code in a gVisor-sandboxed Docker container."""

import logging
import shutil
import subprocess
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)

MAX_OUTPUT_CHARACTERS = 12000
TIMEOUT_SECONDS = 20
SANDBOX_LABEL_NAME = "satyrn-sandbox"
SANDBOX_RUN_IDENTIFIER = uuid4().hex
SANDBOX_DOCKERFILE = Path(__file__).with_name("sandbox.dockerfile")


def get_predecessor_python_version(python_version: str) -> str:
    """Return the Python feature release immediately before python_version."""
    major, minor, *_ = python_version.split(".")
    # The .0 release, which has none of the changes backported to later patch releases
    predecessor_version = f"{major}.{int(minor) - 1}.0"
    return predecessor_version


def truncate(text: str, limit: int = MAX_OUTPUT_CHARACTERS) -> str:
    """Return text cut to limit characters, noting how many were cut."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... [truncated, {len(text) - limit} more characters]"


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


def build_docker_image(image: str, dockerfile: Path, python_version: str) -> str:
    """Build and return image from dockerfile on the python_version base image if needed."""
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0:
        return image

    python_image = get_python_docker_image(python_version)
    python_image_tag = python_image.removeprefix("python:")
    subprocess.run(
        [
            "docker",
            "build",
            "--build-arg",
            f"PYTHON_IMAGE_TAG={python_image_tag}",
            "--tag",
            image,
            "--file",
            str(dockerfile),
            str(dockerfile.parent),
        ],
        check=True,
    )
    return image


def build_sandbox_image(python_version: str) -> str:
    """Build and return the project sandbox image for python_version if needed."""
    return build_docker_image(f"{SANDBOX_LABEL_NAME}:{python_version}", SANDBOX_DOCKERFILE, python_version)


def remove_leftover_containers() -> int:
    """Remove containers this sandbox process left running. Return how many were removed."""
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
    """Remove leftover sandbox containers on exit."""
    try:
        yield
    finally:
        removed_count = remove_leftover_containers()
        if removed_count:
            logger.info("Removed %d leftover sandbox containers", removed_count)


class Sandbox:
    """A Docker container that runs Python code under a fixed Python version."""

    def __init__(self, python_version: str) -> None:
        if not docker_available():
            raise RuntimeError("Docker is not available.")

        self.python_version = python_version
        self.image = build_sandbox_image(python_version)
        self.use_gvisor = gvisor_available()
        if not self.use_gvisor:
            logger.warning("gVisor (runsc) is not registered with Docker; running without sandbox isolation.")

    def run(self, code: str) -> str:
        """Run code in the container. Return its combined output."""
        container_name = f"{SANDBOX_LABEL_NAME}-{uuid4().hex}"
        command = [
            "docker",
            "run",
            "--rm",
            "--log-opt",
            "max-size=10m",
            "--network=none",
            "--memory=512m",
            "--cpus=0.75",
            "--pids-limit=100",
            "--security-opt=no-new-privileges",
            "--cap-drop=ALL",
            "--name",
            container_name,
            "--label",
            f"{SANDBOX_LABEL_NAME}={SANDBOX_RUN_IDENTIFIER}",
            # set the user to nobody
            "-u",
            "65534:65534",
            # lock the file system
            "--read-only",
            # give code a writable working dir in /tmp
            "-w",
            "/tmp",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev",
        ]
        if self.use_gvisor:
            command.append("--runtime=runsc")
        command += [self.image, "python3", "-u", "-c", code]

        try:
            result = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=TIMEOUT_SECONDS
            )
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "--force", container_name], capture_output=True)
            return f"[did not terminate within {TIMEOUT_SECONDS} seconds]"
        return truncate(result.stdout)
