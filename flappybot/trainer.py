"""Trainer — lifecycle only, no threading (yet).

Just holds a status and flips it on start/pause/stop, appending a timestamped log
line for each transition. The UI wires its buttons to these methods and polls
logs() for the log viewer. A real training loop comes later.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

import torch

from . import environment
from .agent import FlappyAgent, AgentInput, AgentOutput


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

    def start(self) -> list[environment.GameState]:
        self.status = Status.RUNNING
        self._log("training started")

        # For now, create an environment and run the untrained agent through it
        agent = FlappyAgent()

        recorded_game_states: list[environment.GameState] = []
        seed = 1
        initial_game_state = environment.make_state(seed)
        current_game_state = initial_game_state
        recorded_game_states.append(current_game_state)
        while not current_game_state.game_over:
            agent_input = _game_state_to_agent_input(current_game_state)
            agent_output = agent([agent_input])[0]
            action = _choose_action(agent_output)
            current_game_state = environment.step(current_game_state, action)
            recorded_game_states.append(current_game_state)

        return recorded_game_states

    def pause(self) -> None:
        self.status = Status.PAUSED
        self._log("training paused")

    def stop(self) -> None:
        self.status = Status.STOPPED
        self._log("training stopped")


def _game_state_to_agent_input(game_state: environment.GameState) -> AgentInput:
    bird_dist_from_floor = 1.0 - game_state.bird.y

    pipes_in_front_of_bird = [
        p
        for p in game_state.pipes
        if p.x + environment.PIPE_WIDTH
        > environment.BIRD_X - environment.BIRD_RADIUS / 2
    ]
    pipes_in_screen_order = sorted(pipes_in_front_of_bird, key=lambda pipe: pipe.x)
    closest_pipe = pipes_in_screen_order[0]

    bird_x_dist_from_closest_pipe = closest_pipe.x - environment.BIRD_X

    bird_y_dist_from_closest_gap_center = closest_pipe.y - game_state.bird.y

    bird_y_vel = game_state.bird.y_vel

    return AgentInput(
        bird_dist_from_floor=bird_dist_from_floor,
        bird_x_dist_from_closest_pipe=bird_x_dist_from_closest_pipe,
        bird_y_dist_from_closest_gap_center=bird_y_dist_from_closest_gap_center,
        bird_y_vel=bird_y_vel,
    )


def _choose_action(agent_output: AgentOutput) -> environment.Action:
    if agent_output.flap_prob >= agent_output.no_flap_prob:
        return environment.Action.FLAP
    else:
        return environment.Action.NO_FLAP
