"""Headless Pi process driven over its RPC protocol."""

import json
import os
import shutil
import tempfile
import threading
from functools import cached_property
from pathlib import Path

from satyrn.dataset.harness.utils import File, check_prerequisites, write_workspace
from satyrn.dataset.utils.container import DockerContainer, build_python_image, gvisor_available

PI_IMAGE_NAME = "satyrn-pi-harness"
PI_PYTHON_VERSION = "3.15"
PI_IMAGE = f"{PI_IMAGE_NAME}:{PI_PYTHON_VERSION}"
PI_DOCKERFILE = Path(__file__).with_name("Dockerfile")
PI_EXTENSION = Path(__file__).with_name("render-payload.ts")


def build_pi_image(image: str = PI_IMAGE) -> str:
    """Build and return the Pi image if needed."""
    if not image.startswith(PI_IMAGE_NAME):
        raise ValueError(f"Expected {PI_IMAGE_NAME}:<python_version>, got {image!r}")
    python_version = image.removeprefix(f"{PI_IMAGE_NAME}:")
    return build_python_image(image, PI_DOCKERFILE, python_version)


class PiHarness:
    """Headless Pi in RPC mode, running in a Docker container."""

    RENDER_TRIGGER_PROMPT = "[RENDER SESSION AND ABORT]"
    COMMAND_TIMEOUT_SECONDS = 300
    MAX_SESSION_CHARACTERS = 100_000

    def __init__(self, model: str, workspace: list[File]) -> None:
        check_prerequisites()
        self.model = model
        self.process = None
        self.workspace_dir = self.root_dir / "workspace"
        self.workspace_dir.mkdir()
        write_workspace(self.workspace_dir, workspace)
        self.container = DockerContainer(
            PI_IMAGE,
            name_prefix="satyrn-pi-harness",
            env={
                "HOME": "/home/agent",
                "USER": "agent",
                "DEEPSEEK_API_KEY": None,
            },
            volumes={
                self.workspace_dir: "/workspace",
            },
            gvisor=gvisor_available(),
            extra_args=["--cap-drop=ALL", "--user", f"{os.getuid()}:{os.getgid()}", "--tmpfs", "/home/agent"],
        )

    @cached_property
    def root_dir(self) -> Path:
        """Create the harness temporary directory."""
        return Path(tempfile.mkdtemp(prefix="satyrn-pi-workspace-"))

    def setup_extensions(self) -> None:
        """Configure the mounted extensions and their Pi arguments."""
        extension_path = "/extensions/render-payload.ts"
        self.payload_dir = self.root_dir / "payload"
        self.payload_dir.mkdir(mode=0o755)
        self.payload_path = self.payload_dir / "payload.json"
        self.payload_path.touch()
        self.payload_path.chmod(0o666)
        self.container.env["PI_RENDER_TRIGGER_PROMPT"] = self.RENDER_TRIGGER_PROMPT
        self.container.env["PI_PAYLOAD_FILE"] = f"/payload/{self.payload_path.name}"
        self.container.volumes[self.payload_dir] = "/payload"
        self.container.volumes[PI_EXTENSION] = f"{extension_path}:ro"
        self.extension_args = ["--no-extensions", "--extension", extension_path]

    def start(self) -> None:
        """Start the container and its Pi process."""
        self.setup_extensions()
        self.container.start()
        self.start_pi(["pi"], ["--no-session"])

    def start_pi(self, command: list[str], session_args: list[str]) -> None:
        """Launch Pi in RPC mode inside the running container."""
        arguments = [
            *command,
            "--mode",
            "rpc",
            *session_args,
            *self.extension_args,
            "--no-skills",
            "--no-context-files",
            "--model",
            self.model,
        ]
        self.process = self.container.popen(arguments)

    def stop(self) -> None:
        """Kill the container and delete its temporary directory."""
        self.container.stop()
        shutil.rmtree(self.root_dir, ignore_errors=True)

    def send_command(self, command: dict, reply_type: str) -> dict:
        """Send an RPC command and return the first stdout record of reply_type."""
        self.process.stdin.write(json.dumps(command) + "\n")
        self.process.stdin.flush()
        watchdog = threading.Timer(self.COMMAND_TIMEOUT_SECONDS, self.container.stop)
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
        if self.process is None:
            self.start()
        self.send_command({"type": "prompt", "message": message}, "agent_settled")
        last_message = self.send_command({"type": "get_messages"}, "response")["data"]["messages"][-1]
        if last_message.get("stopReason") != "stop":
            raise RuntimeError(f"Pi run ended with stopReason {last_message.get('stopReason')!r}")

    def render_session(self) -> str:
        """Return the provider payload of the whole session, as Pi would send it for the next prompt."""
        self.send_command({"type": "prompt", "message": self.RENDER_TRIGGER_PROMPT}, "agent_settled")
        return self.payload_path.read_text()
