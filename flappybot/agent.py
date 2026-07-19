import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_SIZE = 5
HIDDEN_SIZE = 64
OUTPUT_SIZE = 2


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

    def forward(self, world_states: torch.Tensor):
        world_states = self.layer1(world_states)
        world_states = F.relu(world_states)
        world_states = self.layer2(world_states)

        probabilities = F.softmax(world_states, dim=-1)

        return probabilities
