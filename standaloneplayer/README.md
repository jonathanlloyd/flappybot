# Standalone player

A browser-only inference app for a trained flappybot checkpoint. No Python at
runtime, no torch, no build step, no dependencies — just static files.

See `PRD.md` for the requirements this was built to.

## Run

```
make standalone          # from the repo root, serves this folder on :5173
```

or from this directory:

```
python3 -m http.server 5173
```

then open <http://localhost:5173/>.

It must be served over http. Opening `index.html` via `file://` will not work —
the browser blocks the `fetch` of `weights.safetensors`.

## What it does

Press **Play** and the agent plays a full episode live at 30fps, restarting on
the same seed with the same parameters until you press **Stop**. The policy
internals panel shows, every frame, the four features the net sees, both softmax
probabilities, and the action taken.

Edits to the parameter form take effect when you press **Play**, not mid-loop.
Editable: `GRAVITY`, `FLAP_VEL`, `OFFSET_VEL`, `PIPE_WIDTH`, `PIPE_SEPARATION`,
`PIPE_GAP`, `PIPE_COUNT`, `PIPE_PADDING`, plus the seed. `BIRD_X`,
`BIRD_RADIUS` and `HITBOX_SCALE` stay at the values the policy was trained
around.

## Files

| File | What it is |
| --- | --- |
| `index.html` | page, styles, form/canvas/readout skeleton |
| `app.js` | form → run loop → renderer + internals wiring |
| `environment.js` | port of `flappybot/environment.py`, constants passed in as params |
| `policy.js` | port of `flappybot/agent.py` + `trainer._game_state_to_agent_input` / `_choose_action` |
| `safetensors.js` | minimal `.safetensors` parser (header JSON + F32 buffers) |
| `flappy-renderer.js` | vendored from `static/flappy-renderer.js`, sprite URLs made module-relative |
| `weights.safetensors` | copy of `2026-07-25_14-35-19.safetensors` |

Nothing here imports from `flappybot/` at runtime; swapping in a new checkpoint
is a file copy over `weights.safetensors`.

## Two things that differ from `bin/replay`

1. **Seeds are not comparable.** Python seeds a Mersenne Twister; this uses
   mulberry32. Seed 424242 gives a different course here than in `bin/replay` —
   same distribution of pipe gaps, different concrete level.
2. **Inference runs in JS**, as a hand-written `4 → ReLU(64) → 2 → softmax`
   forward pass. It was checked against torch on fixed probe inputs and agrees
   to float32 rounding (~1e-7 on the logits).

The action rule is greedy (`flap_prob >= no_flap_prob`), matching
`trainer._choose_action` — the same rule the eval rollout and `bin/replay` use.
