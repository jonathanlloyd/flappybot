"""Flappy bird game environment step logic"""

from dataclasses import dataclass
from enum import StrEnum
import random

PIPE_WIDTH = 0.1
PIPE_SEPARATION = 0.4
PIPE_GAP = 0.35
PIPE_COUNT = 4
PIPE_PADDING = 0.1
BIRD_X = 0.1  # fixed horizontal position; only pipes/world scroll past it
BIRD_RADIUS = 0.15
GRAVITY = 0.01
# Impulse is matched to the flap cadence so a regularly-flapping bird holds its
# height instead of running off-screen: FLAP_VEL ≈ GRAVITY * (flap_interval+1)/2.
FLAP_VEL = 0.055
OFFSET_VEL = 0.01
HITBOX_SCALE = 0.3


class Action(StrEnum):
    FLAP = "FLAP"
    NO_FLAP = "NO_FLAP"


@dataclass
class PipeState:
    gap: float
    x: float
    y: float


@dataclass
class BirdState:
    y: float
    y_vel: float


@dataclass
class GameState:
    seed: int
    offset: float
    bird_radius: float
    pipe_width: float
    bird: BirdState
    pipes: list[PipeState]
    game_over: bool = False
    immortal: bool = False
    pipes_passed: int = 0


def make_state(seed: int) -> GameState:
    rng = random.Random(seed)

    bird_y = 0.5
    bird_y_vel = 0.0
    pipes = [
        PipeState(
            gap=PIPE_GAP,
            x=1 + i * (PIPE_WIDTH + PIPE_SEPARATION),
            y=clamp(
                rng.random(),
                PIPE_GAP / 2 + PIPE_PADDING,
                1 - (PIPE_GAP / 2 + PIPE_PADDING),
            ),
        )
        for i in range(PIPE_COUNT)
    ]

    return GameState(
        seed=seed,
        offset=0.0,
        bird_radius=BIRD_RADIUS,
        pipe_width=PIPE_WIDTH,
        bird=BirdState(
            y=bird_y,
            y_vel=bird_y_vel,
        ),
        pipes=pipes,
    )


def step(previous_state: GameState, action: Action) -> GameState:
    if previous_state.game_over:
        return previous_state

    offset = previous_state.offset + OFFSET_VEL
    bird_y_vel = previous_state.bird.y_vel

    bird_is_above_screen = previous_state.bird.y - (BIRD_RADIUS / 2 * HITBOX_SCALE) < 0
    if not bird_is_above_screen and action == Action.FLAP:
        bird_y_vel = -FLAP_VEL

    bird_y_vel = bird_y_vel + GRAVITY
    bird_y = previous_state.bird.y + bird_y_vel

    pipes = [
        _move_pipe(pipe, previous_state.seed + int(previous_state.offset) + i)
        for i, pipe in enumerate(previous_state.pipes)
    ]

    collided_with_pipe = any(
        _bird_hit_pipe(bird_y, previous_state.bird_radius * HITBOX_SCALE, pipe)
        for pipe in pipes
    )
    collided_with_floor = bird_y + (BIRD_RADIUS / 2) * HITBOX_SCALE > 1

    game_over = not previous_state.immortal and (
        collided_with_pipe or collided_with_floor
    )

    pipes_passed = previous_state.pipes_passed
    for previous_pipe, current_pipe in zip(previous_state.pipes, pipes):
        current_pipe_passed = _has_passed_bird(current_pipe)
        previous_pipe_passed = _has_passed_bird(previous_pipe)
        if current_pipe_passed and not previous_pipe_passed:
            pipes_passed += 1
            break

    return GameState(
        seed=previous_state.seed,
        offset=offset,
        bird_radius=previous_state.bird_radius,
        pipe_width=previous_state.pipe_width,
        bird=BirdState(
            y=bird_y,
            y_vel=bird_y_vel,
        ),
        pipes=pipes,
        game_over=game_over,
        immortal=previous_state.immortal,
        pipes_passed=pipes_passed,
    )


def _bird_hit_pipe(bird_y: float, bird_radius: float, pipe: PipeState) -> bool:
    """A pipe kills the bird if their (circle/box) bounds overlap outside the gap."""
    bird_left = BIRD_X - bird_radius
    bird_right = BIRD_X + bird_radius
    pipe_left = pipe.x
    pipe_right = pipe.x + PIPE_WIDTH
    if bird_right < pipe_left or bird_left > pipe_right:
        return False

    gap_top = pipe.y - pipe.gap / 2
    gap_bottom = pipe.y + pipe.gap / 2
    bird_top = bird_y - bird_radius
    bird_bottom = bird_y + bird_radius
    return bird_top < gap_top or bird_bottom > gap_bottom


def _has_passed_bird(pipe: PipeState) -> bool:
    return pipe.x + PIPE_WIDTH < BIRD_X - BIRD_RADIUS / 2


def _move_pipe(pipe: PipeState, seed: int) -> PipeState:
    pipe_x = pipe.x - OFFSET_VEL
    pipe_y = pipe.y

    if pipe_x < -PIPE_WIDTH:
        rng = random.Random(seed)
        pipe_x += PIPE_COUNT * (PIPE_WIDTH + PIPE_SEPARATION)
        pipe_y = clamp(
            rng.random(), PIPE_GAP / 2 + PIPE_PADDING, 1 - (PIPE_GAP / 2 + PIPE_PADDING)
        )

    return PipeState(
        gap=PIPE_GAP,
        x=pipe_x,
        y=pipe_y,
    )


def clamp(value: float, min: float, max: float) -> float:
    if value > max:
        return max
    elif value < min:
        return min
    else:
        return value
