# PRD — Flappybot Training / Inference UI

**Status:** Draft — approved via requirements interview 2026-07-05
**Owner:** Jonathan Lloyd
**Context:** Learning project for training a GRPO-based Flappy Bird MLP.

---

## 1. Goal

Build a single-file Flask + HTMX web UI, at `./bin/ui`, for driving and observing
GRPO training of a Flappy Bird MLP policy. The UI lets the user start/pause/resume/stop
training, watch live learning-progress charts, and replay recorded episodes of the bird
playing — rendered in the browser from recorded per-frame state.

This is a learning project; favour clarity and small, readable code over production
robustness.

## 2. Scope

### In scope
- A single Flask application file `./bin/ui` (executable, `#!/usr/bin/env python`).
- Training lifecycle controls: **start, pause, resume, stop**.
- **Live charts** (HTMX polling) of training metrics.
- **Episode replay**: pick a recorded episode and replay it on an HTML canvas.
- A **runnable stub trainer** so the UI works end-to-end today (see §7).
- A precisely-defined Python contract (§6) that the real GRPO trainer will implement later.

### Out of scope (explicitly deferred)
- **Hyperparameter editing in the UI.** Config comes from trainer defaults / a config
  object. The UI may *display* the active config read-only, but does not edit it.
- **Checkpoint save/load and standalone inference.** The "inference" experience is
  episode replay of policies recorded during training, not loading arbitrary checkpoints.
- KL-divergence charting (may be added later; not required now).
- Auth, multi-user, or remote deployment. Single local user, `localhost` only.
- Persistence across restarts — state is in-memory and lost when the UI process exits.

## 3. Key decisions (from requirements interview)

| Area | Decision |
|------|----------|
| UI file location | Single Flask file at `./bin/ui` |
| Relationship to trainer | UI wires into existing code; trainer built separately against §6 contract |
| Trainer execution | **In-process background thread** inside the Flask process |
| Data source | **In-memory shared state** — trainer thread mutates objects the Flask handlers read |
| Game visualization | **Episode replay** — recorded episodes replayed client-side on a canvas |
| Episode data | **Full per-frame state** (no game physics in the browser) |
| Live updates | **HTMX polling** (`hx-trigger="every Nms"`) |
| Front-end assets | **Vendored / offline** — HTMX + chart lib served locally, no CDN/internet needed |
| Stub trainer | **Yes** — ship a runnable fake trainer |
| Metrics charted | Mean reward/return, Episode length/score, Policy loss |

## 4. Architecture

```
┌──────────────────────────── ./bin/ui (Flask process) ────────────────────────────┐
│                                                                                   │
│  Flask HTTP handlers  ──reads──►  TrainingState (shared, in-memory, thread-safe)  │
│        ▲                                     ▲                                     │
│        │ HTMX polling                        │ mutates                            │
│        │                          ┌──────────┴───────────┐                        │
│   Browser (HTMX +                 │  Trainer background   │                        │
│   canvas replay +                 │  thread (GRPO loop)   │                        │
│   vendored JS)                    └───────────────────────┘                        │
└───────────────────────────────────────────────────────────────────────────────────┘
```

- One process. The trainer runs on a **daemon thread**; Flask serves the main thread.
- All cross-thread communication goes through a single `TrainingState` object guarded by
  a `threading.Lock`. Handlers take a short lock, copy what they need, release.
- No database, no files required for operation. In-memory only.

### File layout
Because assets are vendored (offline), the UI is "single file" for the app logic but
needs a place for static JS:

```
bin/
  ui                 # the Flask app (single file, all Python + inline HTML templates)
  ui_assets/         # vendored front-end assets served at /assets/*
    htmx.min.js
    uplot.min.js     # (or chart lib of choice — see §8)
    uplot.min.css
```

`bin/ui` serves `bin/ui_assets/` via a static route. Templates are inline in `bin/ui`
(render_template_string) to keep everything in one file.

## 5. Functional requirements

### 5.1 Layout
Single page with three regions:
1. **Control bar** — Start / Pause / Resume / Stop buttons, current run status
   (`idle | running | paused | stopped | error`), current training step, and a read-only
   summary of the active config.
2. **Charts panel** — live line charts for mean reward, episode length/score, policy loss.
3. **Replay panel** — a canvas plus an episode picker and play/pause/scrub controls.

### 5.2 Controls
- **Start** — begins a new training run (starts the trainer thread). Disabled while a run
  is `running` or `paused`.
- **Pause** — trainer finishes its current step, then idles. Enabled only while `running`.
- **Resume** — continues a paused run. Enabled only while `paused`.
- **Stop** — signals the trainer to stop; thread exits cleanly. Enabled while `running`
  or `paused`.
- Button enable/disable state is derived from run status and re-rendered on each poll.

### 5.3 Live charts (HTMX polling)
- A poller (e.g. `hx-get="/metrics" hx-trigger="every 750ms"`) fetches the latest metrics.
- Charts show the three series vs. training step: **mean reward/return**, **episode
  length/score**, **policy loss**.
- Charts append incrementally; the endpoint returns the full (or windowed) series and the
  client updates the plot. Keep payloads small (e.g. cap history or downsample).
- Polling continues only while a run is active; it may poll at a slow idle rate otherwise.

### 5.4 Episode replay
- During training the trainer records occasional episodes (e.g. best/most-recent per
  N steps) as full per-frame state (§6.3).
- The replay panel lists available episodes (id, step, score). Selecting one loads its
  frames; the canvas renders them.
- Playback controls: play, pause, restart, and a frame scrubber. Playback speed may be
  fixed initially. Rendering reads recorded state only — **no physics in JS**.
- Episode list refreshes via HTMX polling so new episodes appear during training.

### 5.5 Error handling
- If the trainer thread raises, status becomes `error` and the message is surfaced in the
  control bar. The UI must not crash; Start can begin a fresh run.

## 6. Trainer contract (the interface the UI depends on)

The UI depends only on the following. The stub (§7) implements it now; the real GRPO
trainer implements it later. Suggested location: `flappybot` package, imported by `bin/ui`.

### 6.1 Trainer lifecycle

```python
class Trainer:
    def __init__(self, config: TrainConfig, state: "TrainingState") -> None: ...

    def start(self) -> None:
        """Launch the training loop on a background daemon thread. Idempotent-safe:
        raises if already running."""

    def pause(self) -> None:
        """Request pause; the loop stops after the current step. No-op if not running."""

    def resume(self) -> None:
        """Continue a paused loop. No-op if not paused."""

    def stop(self) -> None:
        """Request graceful stop; the thread exits. Safe to call from any state."""
```

The trainer owns the loop; between steps it checks pause/stop flags on `TrainingState`.

### 6.2 Shared state (single source of truth read by Flask)

```python
@dataclass
class MetricPoint:
    step: int
    mean_reward: float
    episode_length: float   # mean survival length / score for the step
    policy_loss: float

@dataclass
class TrainingState:
    lock: threading.Lock
    status: str                 # "idle"|"running"|"paused"|"stopped"|"error"
    step: int
    config: dict                # read-only display of active hyperparameters
    metrics: list[MetricPoint]  # appended per step
    episodes: "OrderedDict[int, Episode]"  # id -> Episode (bounded; oldest evicted)
    error: str | None
    # control flags the trainer polls:
    pause_requested: bool
    stop_requested: bool
```

All reads/writes happen under `lock`. Handlers copy out quickly; the trainer holds the
lock only to append.

### 6.3 Episode schema (full per-frame state)

```python
@dataclass
class Frame:
    t: int                      # frame index
    bird_y: float               # bird vertical position (world units)
    bird_vy: float              # bird vertical velocity
    pipes: list[tuple[float, float, float]]
                                # each pipe: (x, gap_top_y, gap_bottom_y)
    score: int                  # pipes cleared so far
    alive: bool

@dataclass
class Episode:
    id: int
    step: int                   # training step it was recorded at
    total_score: int
    world: dict                 # static geometry: width, height, gravity ref,
                                # pipe_width, bird_x (constants JS needs to draw)
    frames: list[Frame]
```

The browser renders each frame directly from these fields onto a fixed-size canvas using
`world` for scaling. No simulation client-side.

### 6.4 HTTP endpoints (UI-internal)

| Method | Path | Purpose |
|--------|------|---------|
| GET  | `/` | main page |
| POST | `/control/start` | start run → returns updated control-bar fragment |
| POST | `/control/pause` | pause |
| POST | `/control/resume` | resume |
| POST | `/control/stop` | stop |
| GET  | `/status` | control-bar fragment (status, step, button states) |
| GET  | `/metrics` | metrics series as JSON for charts |
| GET  | `/episodes` | episode list fragment |
| GET  | `/episodes/<id>` | full episode frames as JSON for replay |
| GET  | `/assets/<file>` | vendored static assets |

Control endpoints return HTMX fragments; data endpoints return JSON consumed by the
vendored JS.

## 7. Stub trainer (ships now)

A minimal fake `Trainer` implementing §6 so the UI runs end-to-end without the real GRPO
code:
- Runs a loop on a background thread, sleeping briefly per "step".
- Emits synthetic but plausible metrics: mean reward trending up with noise, episode
  length rising, policy loss trending down.
- Generates synthetic episodes with a simple scripted/random bird trajectory and moving
  pipes, populated into `TrainingState.episodes` so replay is exercised.
- Honours pause/resume/stop and sets `status`/`error` correctly.

The real GRPO trainer will later replace the stub behind the same interface with zero UI
changes.

## 8. Technical constraints & choices

- **Python ≥ 3.12** (matches `pyproject.toml`), managed with `uv`.
- **Flask** for the server. Add `flask` to `pyproject.toml` dependencies.
- **HTMX** vendored in `bin/ui_assets/`; loaded via `/assets/htmx.min.js`.
- **Charts**: a small vendored lib (recommend **uPlot** for tiny size + fast live updates)
  or hand-rolled canvas. Whatever is chosen is vendored, not CDN.
- Templates inline in `bin/ui` via `render_template_string` to preserve the single-file
  app.
- Thread safety via a single `threading.Lock` on `TrainingState`.
- Runs on `localhost` only; `flask run` / `app.run(debug=True)` acceptable for a learning
  project. Note: Flask dev reloader + background threads — run with `use_reloader=False`
  or guard the thread so training doesn't double-start.
- Launch: `./bin/ui` (or `uv run ./bin/ui`), then open `http://localhost:<port>`.

## 9. Non-functional

- Simplicity and readability over robustness; heavily-commented where the GRPO/threading
  interaction is subtle.
- Works fully offline (vendored assets).
- Single local user; no security hardening required.

## 10. Open questions / future work

- Add KL-divergence and entropy charts once the real GRPO trainer exists.
- Optional: checkpoint save/load + load-arbitrary-policy inference.
- Optional: persist runs/episodes (JSONL or SQLite) to survive restarts.
- Optional: in-UI hyperparameter editing.
- Confirm chart library choice (uPlot vs hand-rolled canvas) at implementation time.

## 11. Acceptance criteria

1. `./bin/ui` starts a Flask server serving one page with control bar, charts, and replay
   panel, using only vendored (offline) assets.
2. Start begins the stub trainer; Pause/Resume/Stop behave per §5.2 with correct button
   states.
3. The three charts update live via HTMX polling as the stub trains.
4. Recorded episodes appear in the picker during training and replay correctly on the
   canvas from per-frame state, with play/pause/restart/scrub.
5. Swapping the stub `Trainer` for a real one implementing §6 requires no UI changes.
6. The trainer runs on a background thread; the UI stays responsive and never crashes on
   trainer error (status → `error`, message shown).
