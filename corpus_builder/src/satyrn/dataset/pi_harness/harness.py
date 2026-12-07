"""Headless Pi process driven over its RPC protocol."""

import json
import os
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from satyrn.dataset.utils.container import DockerContainer
from satyrn.dataset.utils.sandbox import build_docker_image, docker_available

PI_PYTHON_VERSION = "3.15"
PI_IMAGE = f"satyrn-pi-harness:{PI_PYTHON_VERSION}"
PI_DOCKERFILE = Path(__file__).with_name("Dockerfile")
PI_EXTENSION = Path(__file__).with_name("render-payload.ts")


def build_pi_image() -> str:
    """Build and return the Pi image if needed."""
    return build_docker_image(PI_IMAGE, PI_DOCKERFILE, PI_PYTHON_VERSION)


def check_prerequisites() -> None:
    """Raise RuntimeError unless Docker is available and the model provider key is set."""
    if not docker_available():
        raise RuntimeError("Docker is not available.")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is not set in the environment.")


@dataclass
class File:
    """A text file."""

    name: str
    content: str


class PiHarness:
    """Headless Pi in RPC mode, running in a Docker container."""

    RENDER_TRIGGER_PROMPT = "[RENDER SESSION AND ABORT]"
    COMMAND_TIMEOUT_SECONDS = 300
    MAX_SESSION_CHARACTERS = 100_000

    def __init__(self, model: str, workspace: list[File]) -> None:
        check_prerequisites()
        self.model = model
        self.root_dir = Path(tempfile.mkdtemp(prefix="satyrn-pi-workspace-"))
        self.workspace_dir = self.root_dir / "workspace"
        self.payload_dir = self.root_dir / "payload"
        self.payload_path = self.payload_dir / "payload.json"
        self.workspace_dir.mkdir()
        self.payload_dir.mkdir()
        for file in workspace:
            file_path = self.workspace_dir / file.name
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(file.content)
        self.start()

    def start(self) -> None:
        """Start Pi in a container."""
        self.container = DockerContainer(
            PI_IMAGE,
            workdir="/workspace",
            env={
                "HOME": "/home/agent",
                "USER": "agent",
                "DEEPSEEK_API_KEY": None,
                "PI_RENDER_TRIGGER_PROMPT": self.RENDER_TRIGGER_PROMPT,
                "PI_PAYLOAD_FILE": f"/payload/{self.payload_path.name}",
            },
            volumes={
                self.workspace_dir: "/workspace",
                self.payload_dir: "/payload",
                PI_EXTENSION: "/extensions/render-payload.ts:ro",
            },
            gvisor=True,
            extra_args=["--user", f"{os.getuid()}:{os.getgid()}", "--tmpfs", "/home/agent"],
        )
        self.container_name = self.container.name
        self.container.__enter__()
        self.process = self.container.popen(
            [
                "pi",
                "--mode",
                "rpc",
                "--no-session",
                "--no-extensions",
                "--no-skills",
                "--no-context-files",
                "--model",
                self.model,
                "--extension",
                "/extensions/render-payload.ts",
            ]
        )

    def stop(self) -> None:
        """Kill the container and delete its temporary directory."""
        self.container.stop()
        shutil.rmtree(self.root_dir, ignore_errors=True)

    def send_command(self, command: dict, reply_type: str) -> dict:
        """Send an RPC command and return the first stdout record of reply_type."""
        self.process.stdin.write(json.dumps(command) + "\n")
        self.process.stdin.flush()
        watchdog = threading.Timer(self.COMMAND_TIMEOUT_SECONDS, self.stop)
        watchdog.start()
        session_characters = 0
        try:
            for stdout_line in self.process.stdout:
                if not stdout_line.startswith("{"):
                    continue
                record = json.loads(stdout_line)
                if record["type"] == reply_type:
                    return record
                if record["type"] == "turn_end":
                    session_characters += len(stdout_line)
                    if session_characters > self.MAX_SESSION_CHARACTERS:
                        raise ValueError(f"The session exceeded {self.MAX_SESSION_CHARACTERS} characters")
        finally:
            watchdog.cancel()
        raise RuntimeError(f"Pi exited or timed out before sending {reply_type}")

    def agent_run(self, message: str) -> None:
        """Send a user message, wait until the agent finishes.

        Raise RuntimeError unless the session then ends with an assistant message that stopped normally:

            {"role": "assistant", "stopReason": "stop", ...}       finished
            {"role": "assistant", "stopReason": "aborted", ...}    aborted
            {"role": "assistant", "stopReason": "error", ...}      failed
        """
        self.send_command({"type": "prompt", "message": message}, "agent_settled")
        last_message = self.send_command({"type": "get_messages"}, "response")["data"]["messages"][-1]
        if last_message.get("stopReason") != "stop":
            raise RuntimeError(f"Pi run ended with stopReason {last_message.get('stopReason')!r}")

    def render_session(self) -> str:
        """Return the provider payload of the whole session, as Pi would send it for the next prompt."""
        self.send_command({"type": "prompt", "message": self.RENDER_TRIGGER_PROMPT}, "agent_settled")
        return self.payload_path.read_text()
