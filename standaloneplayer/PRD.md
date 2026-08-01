# Standalone Player — PRD

A self-contained, browser-only inference app for a trained flappybot policy. It
contains **all the code needed for inference and nothing more**: no trainer, no
Python at runtime, no server logic. You point a static server at
`standaloneplayer/`, open it, tweak the game parameters, and watch the agent play.

Requirements below were gathered by interview on 2026-07-28.

---

## 1. Goal

Watch a saved checkpoint play Flappy Bird, and see how it holds up when the world
changes underneath it. The form is the point: the agent was trained under one set
of physics/pipe constants, and this app lets you push those constants around and
observe the policy's reaction frame by frame.

Non-goals: training, weight editing, reward inspection, comparing checkpoints,
mobile-first design.

## 2. Architecture

| Concern | Decision |
| --- | --- |
| Runtime | Browser only. No Python, no Flask, no torch at runtime. |
| Inference | Hand-written forward pass in JS: `4 → Linear → ReLU(64) → Linear → 2 → softmax`. |
| Weights | The `.safetensors` file is fetched and parsed **in the browser** (JSON header + float32 buffer). No export/conversion step. |
| Checkpoint | Exactly one checkpoint ships in the folder and is loaded on page load. No upload, no file picker. |
| Serving | Static files. Any static server (`python -m http.server`, GitHub Pages). `file://` is explicitly **not** supported — `fetch` of the checkpoint would be blocked. |
| Build step | None. Plain ES modules, no bundler, no npm. |
| Environment | `flappybot/environment.py` ported to JS inside this folder. |
| Renderer | Vendored copy of `static/flappy-renderer.js`, same as `bin/ui`/`bin/playtest`/`bin/replay`. |

The app does not import from `flappybot/` at runtime, but its JS env and forward
pass are ports of that code and must stay faithful to it (see §7).

### Proposed file layout

```
standaloneplayer/
  PRD.md
  index.html            page + form + canvas, loads modules
  app.js                wiring: form → run loop → readouts
  environment.js        port of flappybot/environment.py
  policy.js             featurization + forward pass + greedy action rule
  safetensors.js        minimal .safetensors parser
  flappy-renderer.js    vendored copy
  weights.safetensors   the bundled checkpoint
  README.md             how to serve it
```

## 3. Randomness

Seed parity with Python is **not** required. Python's `random.Random(seed)` is
Mersenne Twister; reimplementing it in JS is out of scope. Any small seeded PRNG
(mulberry32 / xorshift32) is fine, provided it is:

- deterministic for a given seed, and
- uniform on `[0, 1)`, since the env uses `rng.random()` for pipe gap centres.

Consequence to document in the README: **seed N here is not seed N in
`bin/replay`.** The pipe layouts differ; only the distribution matches.

The env seeds the RNG in two places, and both port over as-is:
`make_state(seed)` for the initial pipes, and `_move_pipe(seed + int(offset) + i)`
each time a pipe recycles off the left edge.

## 4. Controls (the form)

Editable, defaulting to the constants as committed at HEAD — *not* the working
tree, which currently has `PIPE_SEPARATION` at `0.2`:

| Field | Default | Notes |
| --- | --- | --- |
| `seed` | `424242` | matches `trainer.EVAL_SEED` |
| `GRAVITY` | `0.01` | per-frame downward accel |
| `FLAP_VEL` | `0.055` | flap impulse (applied as `-FLAP_VEL`) |
| `OFFSET_VEL` | `0.01` | world scroll speed |
| `PIPE_WIDTH` | `0.1` | |
| `PIPE_SEPARATION` | `0.4` | |
| `PIPE_GAP` | `0.35` | |
| `PIPE_COUNT` | `4` | integer; changes how many pipes are in flight |
| `PIPE_PADDING` | `0.1` | clamps how close a gap centre gets to ceiling/floor |

Fixed, not exposed: `BIRD_X` (0.1), `BIRD_RADIUS` (0.15), `HITBOX_SCALE` (0.3),
playback FPS (30), max ticks per episode.

Buttons: **Play** and **Stop**.

## 5. Run lifecycle

- Press **Play**: the form values are read once and frozen for the session; an
  episode starts.
- The env and the policy are stepped **live** inside the playback loop at 30fps —
  no precomputed frame array.
- On death, the episode **restarts immediately with the same seed and the same
  frozen params**, and keeps looping until **Stop** is pressed.
- Edits to the form while a loop is running have **no effect** until **Play** is
  pressed again. Pressing Play mid-loop restarts cleanly with the new values.
- A tick cap ends an episode that never dies (same role as
  `MAX_ROLLOUT_TICKS = 5000` in `bin/replay`); it restarts like a death does.

Because the action rule is greedy and the seed is fixed, every iteration of the
loop is byte-identical — the loop exists so a run is always on screen while you
read the internals, not to sample variation.

## 6. Readouts

Only one readout is in scope: **policy internals**, updated every frame.

- the four input features fed to the net, labelled:
  `bird_dist_from_floor`, `bird_x_dist_from_closest_pipe`,
  `bird_y_dist_from_closest_gap_center`, `bird_y_vel`
- `flap_prob` / `no_flap_prob` from the softmax
- the action taken this frame

Explicitly out of scope: live frame/pipe/distance counters, per-episode history,
checkpoint metadata panel. (A visible error message on checkpoint load failure is
still required — see §8.)

## 7. Inference must match training

The action rule is **greedy only**: flap when `flap_prob >= no_flap_prob`. This
matches `trainer._choose_action`, which is what `bin/replay` and the eval rollout
use. No sampling, no toggle.

Featurization is a straight port of `trainer._game_state_to_agent_input`,
including the "pipes in front of the bird" filter
(`p.x + PIPE_WIDTH > BIRD_X - BIRD_RADIUS / 2`), the sort by `x`, and taking the
first. Note this uses the *live* `PIPE_WIDTH` value from the form, so the feature
shifts with the form too.

Weight tensors expected in the checkpoint: `layer1.weight` (64×4),
`layer1.bias` (64), `layer2.weight` (2×64), `layer2.bias` (2), all `F32`.
`nn.Linear` computes `x @ W.T + b`.

## 8. Failure handling

- Checkpoint missing / unfetchable / wrong tensor names or shapes → a visible
  error on the page instead of a silent blank canvas, with the offending detail.
- Non-numeric or empty form fields → refuse to start and say which field.
- `PIPE_COUNT < 1` or geometry that leaves no pipes on screen would break
  featurization (`pipes_in_screen_order[0]` has no `[0]`). Guard the form and
  fail loudly rather than throwing mid-frame.

## 9. Acceptance

1. Served statically, the page loads the bundled checkpoint with no console errors.
2. With default form values, pressing Play produces an agent that visibly plays —
   comparable competence to `make replay` on the same checkpoint (not the same
   episode; see §3).
3. Raising `GRAVITY` or shrinking `PIPE_GAP` visibly degrades it; the internals
   panel updates every frame throughout.
4. Stop halts the loop; Play restarts it with the currently entered values.
5. Nothing under `standaloneplayer/` imports from `flappybot/` at runtime.

## 10. Resolved

1. **Checkpoint:** the latest one, `2026-07-25_14-35-19.safetensors` — the same
   file `bin/replay` hardcodes. Copied in as `weights.safetensors`.
2. **Authorship:** I write all of it, including the featurization and action-rule
   port, since both decisions are already made and frozen in `trainer.py`.
3. **Canvas:** 600×400, same as `bin/replay`. No scaling behaviour for larger
   `PIPE_COUNT`; coordinates stay normalized.

Still unrequested / not built: URL-hash serialization of the form state.

## 11. Implementation notes

- On death the loop holds the final frame briefly (~600ms) before restarting, so
  the renderer's GAME OVER panel is actually visible. Otherwise §5 holds.
- The vendored renderer differs from `static/flappy-renderer.js` in exactly one
  respect: sprite URLs are resolved relative to the module (`import.meta.url`)
  instead of the absolute `/assets/images/` paths the Flask apps serve, so the
  folder works from any static-server subdirectory.
