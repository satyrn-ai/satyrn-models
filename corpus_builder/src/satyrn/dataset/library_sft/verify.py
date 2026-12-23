"""Verify the generated solution and tests in an isolated Docker container."""

import ast
import hashlib
import logging
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from satyrn.dataset.utils.container import DockerContainer, build_docker_image, docker_available, gvisor_available

logger = logging.getLogger(__name__)


def build_image(config: dict) -> str:
    """Cache the verification environment independently of per-idea tests."""
    if not docker_available():
        raise RuntimeError("Docker is not available or its daemon is not running")
    if not gvisor_available():
        logger.warning("gVisor (runsc) is not registered with Docker; running without gVisor isolation.")
    dockerfile = Path(__file__).with_name("Dockerfile")
    requirements = dockerfile.parent / config["name"] / "requirements.txt"
    pin = f"{config['name']}=={config['version']}"
    if pin not in requirements.read_text(encoding="utf-8").splitlines():
        raise ValueError(f"Expected {pin} in {requirements}")
    digest = hashlib.sha256(dockerfile.read_bytes() + requirements.read_bytes()).hexdigest()
    tag = f"satyrn-library-sft-{config['name']}:{digest[:16]}"
    return build_docker_image(tag, dockerfile, context=requirements.parent)


def check_calls(code: str, calls: list[str]) -> None:
    """Require the requested syntactic calls; runtime tests check actual behavior."""
    tree = ast.parse(code)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                found.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                found.add(node.func.attr)
    missing = set(calls) - found
    if missing:
        raise ValueError(f"Missing required API calls: {', '.join(sorted(missing))}")


def check_tests(test_code: str) -> None:
    """Reject obvious empty or disconnected test suites before running pytest."""
    tree = ast.parse(test_code)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "solution":
            imports.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            imports.update(alias.asname or alias.name for alias in node.names if alias.name == "solution")
    if not any(isinstance(node, ast.Name) and node.id in imports for node in ast.walk(tree)):
        raise ValueError("Tests must import and use solution")
    if not any(isinstance(node, ast.Assert) and not isinstance(node.test, ast.Constant) for node in ast.walk(tree)):
        raise ValueError("Tests must assert on observable behavior")


def verify(code: str, test_code: str, calls: list[str], image: str, timeout: int) -> None:
    """Run the same independent tests for each attempt in a fresh container."""
    check_calls(code, calls)
    with TemporaryDirectory() as directory:
        path = Path(directory)
        path.chmod(0o755)
        for name, content in (("solution.py", code), ("test_solution.py", test_code)):
            (path / name).write_text(content, encoding="utf-8")
            (path / name).chmod(0o644)
        container = DockerContainer(
            image,
            workdir="/input",
            env={"PYTHONDONTWRITEBYTECODE": "1"},
            volumes={path: "/input:ro"},
            gvisor=gvisor_available(),
            extra_args=[
                "--network=none",
                "--cap-drop=ALL",
                "-u",
                "65534:65534",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,nosuid,nodev",
            ],
        )
        try:
            result = container.run(
                [
                    "python",
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "-W",
                    "error::DeprecationWarning",
                    "/input/test_solution.py",
                ],
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise ValueError(f"Verification timed out after {timeout}s") from error
        if result.returncode:
            raise ValueError(f"Behavioral verification failed (exit {result.returncode}): {result.stdout[-4000:]}")
        if not re.search(r"\b[1-9]\d* passed\b", result.stdout) or re.search(
            r"\b[1-9]\d* (?:skipped|xfailed|xpassed|deselected)\b", result.stdout
        ):
            raise ValueError(f"Behavioral verification did not execute all tests: {result.stdout[-4000:]}")
