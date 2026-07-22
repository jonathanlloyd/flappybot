from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_SIZE = 4
HIDDEN_SIZE = 64
OUTPUT_SIZE = 2


@dataclass
class AgentInput:
    bird_dist_from_floor: float
    bird_x_dist_from_closest_pipe: float
    bird_y_dist_from_closest_gap_center: float
    bird_y_vel: float

    def as_tuple(self):
        return (
            self.bird_dist_from_floor,
            self.bird_x_dist_from_closest_pipe,
            self.bird_y_dist_from_closest_gap_center,
            self.bird_y_vel,
        )


@dataclass
class AgentOutput:
    logits_tensor: torch.Tensor
    probabilities_tensor: torch.Tensor

    @property
    def flap_prob(self) -> float:
        return self.probabilities_tensor[0].item()

    @property
    def no_flap_prob(self) -> float:
        return self.probabilities_tensor[1].item()


class FlappyAgent(nn.Module):
    def __init__(
        self,
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        output_size=OUTPUT_SIZE,
    ):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.layer2 = nn.Linear(hidden_size, output_size)

    def forward(self, inputs: list[AgentInput]) -> list[AgentOutput]:
        world_states = torch.tensor(
            [input.as_tuple() for input in inputs],
            dtype=torch.float32,
        )

        world_states = self.layer1(world_states)
        world_states = F.relu(world_states)
        world_states = self.layer2(world_states)

        probabilities = F.softmax(world_states, dim=-1)

        return [
            AgentOutput(logits, prob)
            for logits, prob in zip(world_states, probabilities)
        ]
