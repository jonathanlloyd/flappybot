// Inference-side port of flappybot/agent.py + the two trainer functions the
// agent is actually evaluated with: _game_state_to_agent_input (featurization)
// and _choose_action (greedy). Nothing here decides anything the Python code
// hadn't already decided — training owns those choices, this only reproduces
// them.

import { Action, BIRD_X, BIRD_RADIUS } from "./environment.js";

export const INPUT_SIZE = 4;
export const HIDDEN_SIZE = 64;
export const OUTPUT_SIZE = 2;

const EXPECTED_SHAPES = {
  "layer1.weight": [HIDDEN_SIZE, INPUT_SIZE],
  "layer1.bias": [HIDDEN_SIZE],
  "layer2.weight": [OUTPUT_SIZE, HIDDEN_SIZE],
  "layer2.bias": [OUTPUT_SIZE],
};

/** The feature vector the net sees, in AgentInput's field order. */
export const FEATURE_NAMES = [
  "bird_dist_from_floor",
  "bird_x_dist_from_closest_pipe",
  "bird_y_dist_from_closest_gap_center",
  "bird_y_vel",
];

export class FlappyAgent {
  /** Build from parsed safetensors, failing loudly on anything unexpected. */
  constructor(tensors) {
    for (const [name, shape] of Object.entries(EXPECTED_SHAPES)) {
      const tensor = tensors[name];
      if (!tensor) {
        throw new Error(
          `checkpoint is missing "${name}" (found: ${Object.keys(tensors).join(", ") || "nothing"})`,
        );
      }
      if (String(tensor.shape) !== String(shape)) {
        throw new Error(
          `checkpoint "${name}" has shape [${tensor.shape}], expected [${shape}]`,
        );
      }
    }

    this.layer1Weight = tensors["layer1.weight"].data;
    this.layer1Bias = tensors["layer1.bias"].data;
    this.layer2Weight = tensors["layer2.weight"].data;
    this.layer2Bias = tensors["layer2.bias"].data;
  }

  /**
   * 4 -> Linear -> ReLU(64) -> Linear -> 2 -> softmax.
   * nn.Linear computes x @ W.T + b, so row `o` of the weight tensor dots the
   * whole input.
   */
  forward(features) {
    const hidden = new Float32Array(HIDDEN_SIZE);
    for (let o = 0; o < HIDDEN_SIZE; o += 1) {
      let sum = this.layer1Bias[o];
      for (let i = 0; i < INPUT_SIZE; i += 1) {
        sum += this.layer1Weight[o * INPUT_SIZE + i] * features[i];
      }
      hidden[o] = sum > 0 ? sum : 0; // relu
    }

    const logits = new Float32Array(OUTPUT_SIZE);
    for (let o = 0; o < OUTPUT_SIZE; o += 1) {
      let sum = this.layer2Bias[o];
      for (let i = 0; i < HIDDEN_SIZE; i += 1) {
        sum += this.layer2Weight[o * HIDDEN_SIZE + i] * hidden[i];
      }
      logits[o] = sum;
    }

    return { logits, probabilities: softmax(logits) };
  }
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = Array.from(logits, (value) => Math.exp(value - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((value) => value / total);
}

/** Port of trainer._game_state_to_agent_input. Returns AgentInput's tuple order. */
export function gameStateToFeatures(state, params) {
  const pipesInFrontOfBird = state.pipes.filter(
    (p) => p.x + params.pipeWidth > BIRD_X - BIRD_RADIUS / 2,
  );
  if (pipesInFrontOfBird.length === 0) {
    throw new Error(
      "no pipe is in front of the bird, so there is nothing to featurize — " +
        "check PIPE_COUNT / PIPE_SEPARATION",
    );
  }
  const closestPipe = pipesInFrontOfBird.sort((a, b) => a.x - b.x)[0];

  return [
    1.0 - state.bird.y, // bird_dist_from_floor
    closestPipe.x - BIRD_X, // bird_x_dist_from_closest_pipe
    closestPipe.y - state.bird.y, // bird_y_dist_from_closest_gap_center
    state.bird.yVel, // bird_y_vel
  ];
}

/** Port of trainer._choose_action — greedy, the rule eval and bin/replay use. */
export function chooseAction(probabilities) {
  const [flapProb, noFlapProb] = probabilities;
  return flapProb >= noFlapProb ? Action.FLAP : Action.NO_FLAP;
}
