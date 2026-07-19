"""Trainer — lifecycle only, no threading (yet).

Just holds a status and flips it on start/pause/stop, appending a timestamped log
line for each transition. The UI wires its buttons to these methods and polls
logs() for the log viewer. A real training loop comes later.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

import torch

from .agent import FlappyAgent


class Status(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"


class Trainer:
    def __init__(self) -> None:
        self.status = Status.IDLE
        self._logs: list[str] = []
        self._agent = FlappyAgent()

    def _log(self, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self._logs.append(f"[{timestamp}] {message}")

    def logs(self) -> list[str]:
        return self._logs

    def start(self) -> None:
        self.status = Status.RUNNING
        self._log("training started")

        dummy_states = torch.randn(5, 5)
        probabilities = self._agent(dummy_states)

        self._log(f"Shape: {probabilities.shape}")
        self._log(f"Probs: {probabilities}")

    def pause(self) -> None:
        self.status = Status.PAUSED
        self._log("training paused")

    def stop(self) -> None:
        self.status = Status.STOPPED
        self._log("training stopped")
