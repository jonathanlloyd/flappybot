import pytest

from flappybot.environment import (
    Action,
    BirdState,
    GameState,
    PipeState,
    step,
    make_state,
)


def test_initial_state():
    # GIVEN a fixed seed
    seed = 1

    # WHEN make_state is called
    game_state = make_state(seed)

    # THEN the correct structure should be returned
    assert isinstance(game_state, GameState)
    assert isinstance(game_state.seed, int)
    assert isinstance(game_state.offset, float)
    assert isinstance(game_state.bird, BirdState)
    assert isinstance(game_state.pipes, list)
    assert all(isinstance(p, PipeState) for p in game_state.pipes)

    # AND the offset should be 0
    assert game_state.offset == 0.0

    # AND the bird should be on screen
    bird = game_state.bird
    assert isinstance(bird.y, float)
    assert isinstance(bird.y_vel, float)
    assert 0.0 <= bird.y <= 1.0

    # AND the bird should have 0 velocity
    assert bird.y_vel == 0.0

    # AND some pipes should be spawned
    pipes = game_state.pipes
    assert len(pipes) > 0
    for p in pipes:
        assert isinstance(p.x, float)
        assert isinstance(p.y, float)
        assert isinstance(p.gap, float)
        # AND there should be a gap for each pipe
        assert 0.0 < p.gap <= 1.0
        # AND the gap should be on screen
        assert 0.0 <= p.y < 1.0
        # AND the pipes should spawn off screen
        assert p.x >= 1.0

    # AND the pipes should be evenly spaced
    xs = [p.x for p in pipes]
    assert xs == sorted(xs)
    spacings = [b - a for a, b in zip(xs, xs[1:])]
    if spacings:
        assert all(s > 0 for s in spacings)
        assert all(s == pytest.approx(spacings[0]) for s in spacings)


def test_gravity():
    # GIVEN a fixed seed
    seed = 1

    # AND the action is NO_FLAP
    action = Action.NO_FLAP

    # WHEN several time steps pass
    initial_state = make_state(seed)

    current_state = initial_state
    for _ in range(0, 10):
        current_state = step(current_state, action)

    # THEN the bird should move downward
    assert current_state.bird.y_vel > 0.0
    assert current_state.bird.y > initial_state.bird.y


def test_flapping():
    # GIVEN a fixed seed
    seed = 1

    # AND several time steps have passed
    initial_state = make_state(seed)

    current_state = initial_state
    for _ in range(0, 5):
        current_state = step(current_state, Action.NO_FLAP)

    # AND the action is FLAP
    action = Action.FLAP

    # WHEN a time step passes
    current_state = step(current_state, action)

    # THEN the bird should be moving upward
    assert current_state.bird.y_vel < 0.0


def test_flap_does_nothing_above_screen():
    # GIVEN a bird above the top of the screen
    initial_state = make_state(1)
    initial_state.bird.y = -0.5
    initial_state.bird.y_vel = 0.02

    # WHEN we step from that position with FLAP vs NO_FLAP
    flapped = step(initial_state, Action.FLAP)
    not_flapped = step(initial_state, Action.NO_FLAP)

    # THEN the flap had no effect — the bird falls exactly as it would have anyway
    assert flapped.bird.y == not_flapped.bird.y
    assert flapped.bird.y_vel == not_flapped.bird.y_vel


def test_offset():
    # GIVEN a fixed seed
    seed = 1

    # WHEN several time steps have passed
    initial_state = make_state(seed)

    current_state = initial_state
    for _ in range(0, 5):
        current_state = step(current_state, Action.NO_FLAP)

    # THEN the offset should increase
    assert current_state.offset > initial_state.offset


def test_pipes_move_left_linked_to_offset():
    # GIVEN a fixed seed (no pipe wraps this early in the run)
    initial_state = make_state(1)

    # WHEN a single step passes
    current_state = step(initial_state, Action.NO_FLAP)

    # THEN every pipe moves left by the same amount
    deltas = [b.x - a.x for a, b in zip(initial_state.pipes, current_state.pipes)]
    assert all(d == pytest.approx(deltas[0]) for d in deltas)
    assert deltas[0] < 0.0

    # AND the offset advances by that same speed (pipe/offset velocity is linked)
    assert (current_state.offset - initial_state.offset) == pytest.approx(-deltas[0])


def test_pipe_count_is_constant():
    # GIVEN a fixed seed
    state = make_state(1)
    count = len(state.pipes)

    # WHEN many steps pass THEN pipes recycle rather than spawn/despawn,
    # so the count never changes
    for _ in range(100):
        state = step(state, Action.NO_FLAP)
        assert len(state.pipes) == count


def test_pipes_wrap_instead_of_drifting_away():
    # GIVEN a fixed seed
    state = make_state(1)
    state.immortal = True
    min_x = min(p.x for p in state.pipes)

    # WHEN enough steps pass for pipes to cross the screen several times
    saw_wrap = False
    for _ in range(200):
        prev_xs = [p.x for p in state.pipes]
        state = step(state, Action.NO_FLAP)
        # a wrap shows up as a pipe jumping back toward the right
        if any(b > a for a, b in zip(prev_xs, [p.x for p in state.pipes])):
            saw_wrap = True
        min_x = min(min_x, min(p.x for p in state.pipes))

    # THEN pipes recycle rather than marching off to -infinity
    assert saw_wrap
    assert min_x > -1.0


def test_wrap_preserves_even_spacing():
    # GIVEN a fixed seed
    state = make_state(1)

    # WHEN many steps pass THEN pipes stay evenly spaced at every step
    for _ in range(200):
        xs = sorted(p.x for p in state.pipes)
        spacings = [b - a for a, b in zip(xs, xs[1:])]
        assert all(s == pytest.approx(spacings[0]) for s in spacings)
        state = step(state, Action.NO_FLAP)


def test_death_by_pipe():
    # GIVEN a game state where the bird is overlapping a pipe
    initial_state = make_state(1)
    initial_state.bird.y = 0.5
    initial_state.bird.y_vel = 0.0
    initial_state.pipes[0].x = 0.1
    initial_state.pipes[0].y = 0.1

    # WHEN we step forward once
    current_state = step(initial_state, Action.NO_FLAP)

    # THEN the game should be over after the step
    assert initial_state.game_over is False
    assert current_state.game_over is True


def test_death_by_floor():
    # GIVEN a game state with no pipes
    initial_state = make_state(1)
    initial_state.bird.y = 0.9
    initial_state.bird.y_vel = 0.0
    initial_state.pipes = []

    # WHEN we step forward many times
    current_state = initial_state
    for _ in range(0, 500):
        current_state = step(current_state, Action.NO_FLAP)

    # THEN the game should be over
    assert initial_state.game_over is False
    assert current_state.game_over is True


def test_deterministic_from_seed():
    # GIVEN two runs from the same seed
    a = make_state(1)
    b = make_state(1)

    # WHEN the same steps are applied to both
    for _ in range(50):
        a = step(a, Action.NO_FLAP)
        b = step(b, Action.NO_FLAP)

    # THEN the resulting states are identical (fresh gaps included)
    assert a == b
