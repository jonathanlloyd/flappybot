"""Trainer — lifecycle only, no threading (yet).

Just holds a status and flips it on start/pause/stop, appending a timestamped log
line for each transition. The UI wires its buttons to these methods and polls
logs() for the log viewer. A real training loop comes later.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
import random
import statistics

from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from . import environment
from .agent import FlappyAgent, AgentInput, AgentOutput


GROUP_SIZE = 10
NUM_EPOCHS = 3000
SAMPLE_SEED = 1
EVAL_SEED = 424242  # a layout not used during training, to watch the trained agent play


class Status(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"


@dataclass
class RecordedTrajectoryAction:
    agent_output: AgentOutput
    selected_action: environment.Action
    game_state: environment.GameState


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

        # Create an agent with random weights
        # For each epoch:
        #   For i in range(0, GROUP_SIZE):
        #     create a new game state (same seed per epoch)
        #     while not game over:
        #       create next game state
        #       record final probabilities (with gradient hookups)
        #     record trajectory
        #   calculate rewards
        #   calculate loss per action per trajectory
        #   run backprop on all actions scaled by reward

        agent = FlappyAgent()
        rng = random.Random(SAMPLE_SEED)

        optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)

        for epoch_index in range(0, NUM_EPOCHS):
            trajectory_recordings: dict[int, list[RecordedTrajectoryAction]] = {
                i: [] for i in range(0, GROUP_SIZE)
            }

            trajectory_states = [
                environment.make_state(epoch_index // 1000)
                for _ in range(0, GROUP_SIZE)
            ]
            while not all([state.game_over for state in trajectory_states]):
                agent_inputs = [
                    _game_state_to_agent_input(state) for state in trajectory_states
                ]
                agent_outputs = agent(agent_inputs)
                agent_actions = [
                    _sample_action(output, rng) for output in agent_outputs
                ]
                for trajectory_id in range(0, GROUP_SIZE):
                    trajectory_recordings[trajectory_id].append(
                        RecordedTrajectoryAction(
                            agent_output=agent_outputs[trajectory_id],
                            selected_action=agent_actions[trajectory_id],
                            game_state=trajectory_states[trajectory_id],
                        )
                    )
                trajectory_states = [
                    environment.step(state, action)
                    for state, action in zip(trajectory_states, agent_actions)
                ]

            clipped_trajectory_recordings: dict[int, list[RecordedTrajectoryAction]] = (
                {}
            )
            for trajectory_id, recordings in trajectory_recordings.items():
                death_clipped_recordings = []
                for r in recordings:
                    if not r.game_state.game_over:
                        death_clipped_recordings.append(r)
                    else:
                        death_clipped_recordings.append(r)
                        break
                clipped_trajectory_recordings[trajectory_id] = death_clipped_recordings

            rewards = {
                trajectory_id: _state_recordings_to_reward(
                    [r.game_state for r in recordings]
                )
                for trajectory_id, recordings in clipped_trajectory_recordings.items()
            }

            mean = statistics.mean(rewards.values())
            self._log(f"epoch {epoch_index}: mean reward={mean}")
            std = statistics.stdev(rewards.values())
            epsilon = 1e-8

            advantages = {
                trajectory_id: (reward - mean) / (std + epsilon)
                for trajectory_id, reward in rewards.items()
            }

            cross_entropy_values = {
                trajectory_id: [
                    F.cross_entropy(
                        r.agent_output.logits_tensor,
                        (
                            torch.tensor(
                                0 if r.selected_action == environment.Action.FLAP else 1
                            )
                        ),
                    )
                    for r in recordings
                ]
                for trajectory_id, recordings in clipped_trajectory_recordings.items()
            }

            scaled_cross_entropy_values = {
                trajectory_id: [
                    advantages[trajectory_id] * ce_value for ce_value in ce_values
                ]
                for trajectory_id, ce_values in cross_entropy_values.items()
            }

            all_scaled_ce_values = [
                ce_value
                for ce_values in scaled_cross_entropy_values.values()
                for ce_value in ce_values
            ]
            loss = torch.stack(all_scaled_ce_values).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Save the model weights to disk
        model_weights = agent.state_dict()
        model_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        save_file(model_weights, f"{model_id}.safetensors")

        # Eval rollout: run the trained agent greedily through one fresh episode
        # and return every frame so the UI can replay it.
        eval_states: list[environment.GameState] = []
        eval_state = environment.make_state(EVAL_SEED)
        eval_states.append(eval_state)
        with torch.no_grad():
            num_steps = 0
            while not eval_state.game_over and num_steps < 9999:
                agent_input = _game_state_to_agent_input(eval_state)
                agent_output = agent([agent_input])[0]
                action = _choose_action(agent_output)
                eval_state = environment.step(eval_state, action)
                eval_states.append(eval_state)
                num_steps += 1

        self._log(f"eval rollout: survived {len(eval_states)} frames")
        return eval_states

    def pause(self) -> None:
        self.status = Status.PAUSED
        self._log("training paused")

    def stop(self) -> None:
        self.status = Status.STOPPED
        self._logs = []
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


def _sample_action(agent_output: AgentOutput, rng: random.Random) -> environment.Action:
    random_value = rng.random()
    if random_value > agent_output.no_flap_prob:
        return environment.Action.FLAP
    else:
        return environment.Action.NO_FLAP


def _choose_action(agent_output: AgentOutput) -> environment.Action:
    if agent_output.flap_prob >= agent_output.no_flap_prob:
        return environment.Action.FLAP
    else:
        return environment.Action.NO_FLAP


def _state_recordings_to_reward(states: list[environment.GameState]) -> float:
    if not len(states):
        return 0.0

    fly_to_center_reward = 0.0
    for game_state in states:
        pipes_in_front_of_bird = [
            p
            for p in game_state.pipes
            if p.x + environment.PIPE_WIDTH
            > environment.BIRD_X - environment.BIRD_RADIUS / 2
        ]
        pipes_in_screen_order = sorted(pipes_in_front_of_bird, key=lambda pipe: pipe.x)
        closest_pipe = pipes_in_screen_order[0]
        bird_y_dist_from_closest_gap_center = closest_pipe.y - game_state.bird.y
        fly_to_center_reward += -abs(bird_y_dist_from_closest_gap_center)

    terminal_state = states[len(states) - 1]
    survival_time_reward = terminal_state.offset * 100
    pipes_passed_reward = terminal_state.pipes_passed * 10

    return fly_to_center_reward + survival_time_reward + pipes_passed_reward
