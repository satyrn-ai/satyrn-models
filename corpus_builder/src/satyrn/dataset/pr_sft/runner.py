"""Run pull request tasks against their tests in Docker."""

import json
import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from satyrn.dataset.agentic_sft import extract_session
from satyrn.dataset.harness.pi.harness import PiHarness, build_pi_image
from satyrn.dataset.inputs.repos import ClonedRepo
from satyrn.dataset.pr_sft.repos import PullRequestCommit, RepoConfig
from satyrn.dataset.utils.container import DockerContainer, build_docker_image, docker_image_exists

logger = logging.getLogger(__name__)


class TddContainer(DockerContainer):
    """Run a pull request task in an isolated checkout."""

    def __init__(self, image: str) -> None:
        super().__init__(
            image,
            name_prefix="satyrn-pr-sft",
            workdir="/workspace/repo",
            env={"DEEPSEEK_API_KEY": None},
            memory="4g",
            cpus=2,
            pids_limit=256,
        )

    def prepare(self, commit: PullRequestCommit, install_cmd: str) -> None:
        """Check out the parent with the pull request's tests and dependencies."""
        self.exec(["bash", "/opt/pr_sft/prepare_pr.sh", commit.commit_sha, install_cmd], check=True)

    def run_tests(
        self, test_files: list[str], pytest_k_expression: str | None, timeout_seconds: int
    ) -> subprocess.CompletedProcess[str]:
        """Run the selected tests as the agent."""
        command = ["runuser", "-u", "agent", "--", "pytest", "-o", "cache_dir=/tmp/pytest_cache"]
        if pytest_k_expression:
            command.extend(["-k", pytest_k_expression])
        command.extend(["--", *test_files])
        return self.exec(command, timeout=timeout_seconds)

    def verify_test_hashes(self, expected_hashes: dict[str, str]) -> bool:
        """Check the selected tests against their committed contents."""
        for path, digest in expected_hashes.items():
            result = self.exec(["sha256sum", "--zero", "--", path])
            if result.returncode or result.stdout != f"{digest}  {path}\0":
                return False
        return True


class TddPiHarness(PiHarness):
    """Run Pi in a prepared pull request checkout."""

    # MAX_SESSION_CHARACTERS = 448_512  # approx. 96k tokens
    MAX_SESSION_CHARACTERS = 655_360  # approx. 128k tokens

    def __init__(self, container: TddContainer, model: str) -> None:
        self.container = container
        self.model = model
        self.process = None

    def start(self) -> None:
        """Start Pi with session recording enabled."""
        self.start_pi(["runuser", "-u", "agent", "--", "pi"], ["--session", "/home/agent/session.jsonl"])

    def stop(self) -> None:
        """Stop the container and release the Pi process."""
        super().stop()
        if self.process is not None:
            self.process.communicate()

    def save_session(self, destination: Path) -> Path:
        """Copy the recorded Pi session to destination."""
        return self.container.copy_out("/home/agent/session.jsonl", destination)


@dataclass(frozen=True)
class TddRunner:
    """Run tasks with a shared image and agent model."""

    image: str
    agent_model: str
    install_cmd: str
    sessions_directory: Path | None = None
    max_baseline_seconds: int = 60

    def agent_run(
        self,
        commit: PullRequestCommit,
        task_prompt: str,
        test_files: list[str],
        pytest_k_expression: str | None,
    ) -> dict | None:
        """Return the dataset row if the agent makes the selected tests pass."""
        if not test_files:
            return None
        expected_hashes = commit.compute_test_hashes(test_files)
        container = TddContainer(self.image)
        harness = TddPiHarness(container, self.agent_model)
        try:
            harness.setup_extensions()
            container.start()
            container.prepare(commit, self.install_cmd)
            baseline = container.run_tests(test_files, pytest_k_expression, self.max_baseline_seconds)
            if baseline.returncode == 0:
                logger.info("Tests already pass for %s", commit.commit_sha)
                return None
            harness.agent_run(task_prompt)
            if not container.verify_test_hashes(expected_hashes):
                logger.warning("Test contents changed for %s", commit.commit_sha)
                return None
            result = container.run_tests(test_files, pytest_k_expression, timeout_seconds=300)
            if result.returncode:
                logger.info("Tests failed for %s\n%s\n%s", commit.commit_sha, result.stdout, result.stderr)
                return None
            payload = json.loads(harness.render_session())
            if os.environ["DEEPSEEK_API_KEY"] in json.dumps(payload):
                raise ValueError("The agent session contains the API key")
            prompt, completion = extract_session(payload["messages"], task_prompt)
            if self.sessions_directory is not None:
                prefix = "commit"
                if commit.pull_request_number is not None:
                    prefix = f"pr{commit.pull_request_number}"
                destination = self.sessions_directory / f"{prefix}_{commit.commit_sha}.jsonl"
                harness.save_session(destination)
            return {"prompt": prompt, "completion": completion, "tools": payload["tools"]}
        except (RuntimeError, ValueError, subprocess.SubprocessError) as error:
            logger.warning("Task failed for %s: %s", commit.commit_sha, error)
            return None
        finally:
            harness.stop()


def build_tdd_image(config: RepoConfig, repository: ClonedRepo) -> str:
    """Build the target image on demand and return its image reference."""
    image = f"satyrn-pr-sft-{config.name}:latest"
    if docker_image_exists(image):
        return image

    if (base_image := config.base_image) is None:
        base_image = build_pi_image()
    dockerfile = Path(__file__).with_name("docker") / "tdd.dockerfile"
    with TemporaryDirectory() as directory:
        context = Path(directory)
        repository.stage_local_clone(context / "repo")
        copyfile(dockerfile.with_name("prepare_pr.sh"), context / "prepare_pr.sh")
        build_args = {"BASE_IMAGE": base_image, "INSTALL_CMD": config.install_cmd}
        image_reference = build_docker_image(image, dockerfile, context=context, build_args=build_args)
        return image_reference
