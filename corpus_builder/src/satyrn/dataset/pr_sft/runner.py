"""Run pull request tasks against their tests in Docker."""

import subprocess
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Self

from satyrn.dataset.harness.pi.harness import PI_IMAGE, PiHarness, build_pi_image
from satyrn.dataset.inputs.repos import ClonedRepo
from satyrn.dataset.pr_sft.repos import PullRequestCommit, RepoConfig
from satyrn.dataset.utils.container import DockerContainer, build_docker_image, docker_image_exists


class TddContainer(DockerContainer):
    """Run a pull request task in an isolated checkout."""

    def __init__(self, config: RepoConfig) -> None:
        super().__init__(
            config.image,
            name_prefix="satyrn-pr-sft",
            workdir="/workspace/repo",
            env={"DEEPSEEK_API_KEY": None, **config.env},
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
    COMMAND_TIMEOUT_SECONDS = 900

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

    def __enter__(self) -> Self:
        """Configure extensions and start the container."""
        self.setup_extensions()
        self.container.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Stop the container and release the Pi process."""
        self.stop()

    def save_session(self, destination: Path) -> Path:
        """Copy the recorded Pi session to destination."""
        return self.container.copy_out("/home/agent/session.jsonl", destination)


def build_tdd_image(config: RepoConfig, repository: ClonedRepo) -> str:
    """Build the target image on demand and return its image reference."""
    image = config.image
    if docker_image_exists(image):
        return image

    target_base = config.base_image if config.base_image is not None else PI_IMAGE
    base_image = build_pi_image(target_base)
    dockerfile = Path(__file__).with_name("docker") / "tdd.dockerfile"
    with TemporaryDirectory() as directory:
        context = Path(directory)
        repository.stage_local_clone(context / "repo")
        copyfile(dockerfile.with_name("prepare_pr.sh"), context / "prepare_pr.sh")
        build_args = {"BASE_IMAGE": base_image, "INSTALL_CMD": config.install_cmd}
        image_reference = build_docker_image(image, dockerfile, context=context, build_args=build_args)
        return image_reference
