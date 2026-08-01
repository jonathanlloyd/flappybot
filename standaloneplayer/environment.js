// Port of flappybot/environment.py.
//
// One deliberate difference: the constants the Python module holds at module
// scope are passed in as a `params` object here, because the whole point of
// this app is editing them. Fixed geometry (BIRD_X, BIRD_RADIUS, HITBOX_SCALE)
// stays constant — the policy was trained around it.
//
// The other difference is the RNG. Python seeds a Mersenne Twister; this uses
// mulberry32, so seed N here is NOT seed N in bin/replay. Same distribution of
// pipe gaps, different concrete courses.

export const BIRD_X = 0.1;
export const BIRD_RADIUS = 0.15;
export const HITBOX_SCALE = 0.3;

export const Action = { FLAP: "FLAP", NO_FLAP: "NO_FLAP" };

/** The editable constants, at the values the checkpoint was trained under. */
export const DEFAULT_PARAMS = {
  gravity: 0.01,
  flapVel: 0.055,
  offsetVel: 0.01,
  pipeWidth: 0.1,
  pipeSeparation: 0.4,
  pipeGap: 0.35,
  pipeCount: 4,
  pipePadding: 0.1,
};

export function clamp(value, min, max) {
  if (value > max) return max;
  if (value < min) return min;
  return value;
}

/** Seeded PRNG, uniform on [0, 1). Fresh instance per seed, like random.Random. */
function makeRng(seed) {
  let state = seed >>> 0;
  return function random() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomGapCentre(random, params) {
  return clamp(
    random(),
    params.pipeGap / 2 + params.pipePadding,
    1 - (params.pipeGap / 2 + params.pipePadding),
  );
}

export function makeState(seed, params) {
  const random = makeRng(seed);

  const pipes = [];
  for (let i = 0; i < params.pipeCount; i += 1) {
    pipes.push({
      gap: params.pipeGap,
      x: 1 + i * (params.pipeWidth + params.pipeSeparation),
      y: randomGapCentre(random, params),
    });
  }

  return {
    seed,
    offset: 0.0,
    birdRadius: BIRD_RADIUS,
    pipeWidth: params.pipeWidth,
    bird: { y: 0.5, yVel: 0.0 },
    pipes,
    gameOver: false,
    immortal: false,
    pipesPassed: 0,
  };
}

export function step(previousState, action, params) {
  if (previousState.gameOver) return previousState;

  const offset = previousState.offset + params.offsetVel;
  let birdYVel = previousState.bird.yVel;

  const birdIsAboveScreen =
    previousState.bird.y - (BIRD_RADIUS / 2) * HITBOX_SCALE < 0;
  if (!birdIsAboveScreen && action === Action.FLAP) {
    birdYVel = -params.flapVel;
  }

  birdYVel = birdYVel + params.gravity;
  const birdY = previousState.bird.y + birdYVel;

  const pipes = previousState.pipes.map((pipe, i) =>
    movePipe(
      pipe,
      previousState.seed + Math.trunc(previousState.offset) + i,
      params,
    ),
  );

  const collidedWithPipe = pipes.some((pipe) =>
    birdHitPipe(birdY, previousState.birdRadius * HITBOX_SCALE, pipe, params),
  );
  const collidedWithFloor = birdY + (BIRD_RADIUS / 2) * HITBOX_SCALE > 1;

  const gameOver =
    !previousState.immortal && (collidedWithPipe || collidedWithFloor);

  let pipesPassed = previousState.pipesPassed;
  for (let i = 0; i < pipes.length; i += 1) {
    const currentPipePassed = hasPassedBird(pipes[i], params);
    const previousPipePassed = hasPassedBird(previousState.pipes[i], params);
    if (currentPipePassed && !previousPipePassed) {
      pipesPassed += 1;
      break;
    }
  }

  return {
    seed: previousState.seed,
    offset,
    birdRadius: previousState.birdRadius,
    pipeWidth: previousState.pipeWidth,
    bird: { y: birdY, yVel: birdYVel },
    pipes,
    gameOver,
    immortal: previousState.immortal,
    pipesPassed,
  };
}

/** A pipe kills the bird if their (circle/box) bounds overlap outside the gap. */
function birdHitPipe(birdY, birdRadius, pipe, params) {
  const birdLeft = BIRD_X - birdRadius;
  const birdRight = BIRD_X + birdRadius;
  const pipeLeft = pipe.x;
  const pipeRight = pipe.x + params.pipeWidth;
  if (birdRight < pipeLeft || birdLeft > pipeRight) return false;

  const gapTop = pipe.y - pipe.gap / 2;
  const gapBottom = pipe.y + pipe.gap / 2;
  return birdY - birdRadius < gapTop || birdY + birdRadius > gapBottom;
}

function hasPassedBird(pipe, params) {
  return pipe.x + params.pipeWidth < BIRD_X - BIRD_RADIUS / 2;
}

function movePipe(pipe, seed, params) {
  let pipeX = pipe.x - params.offsetVel;
  let pipeY = pipe.y;

  if (pipeX < -params.pipeWidth) {
    pipeX += params.pipeCount * (params.pipeWidth + params.pipeSeparation);
    pipeY = randomGapCentre(makeRng(seed), params);
  }

  return { gap: params.pipeGap, x: pipeX, y: pipeY };
}

/** Shape a state into the payload flappy-renderer.js expects. */
export function serialize(state) {
  return {
    birdX: BIRD_X,
    birdY: state.bird.y,
    birdVel: state.bird.yVel,
    birdRadius: state.birdRadius,
    pipeWidth: state.pipeWidth,
    pipes: state.pipes.map((p) => ({ gap: p.gap, x: p.x, y: p.y })),
    offset: state.offset,
    gameOver: state.gameOver,
  };
}
