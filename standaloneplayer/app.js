// Wiring: checkpoint -> form -> live rollout loop -> renderer + internals panel.

import FlappyRenderer from "./flappy-renderer.js";
import { loadSafetensors } from "./safetensors.js";
import {
  DEFAULT_PARAMS,
  makeState,
  serialize,
  step,
} from "./environment.js";
import {
  FEATURE_NAMES,
  FlappyAgent,
  chooseAction,
  gameStateToFeatures,
} from "./policy.js";

const WEIGHTS_URL = new URL("./weights.safetensors", import.meta.url);
const FPS = 30;
const MAX_TICKS = 5000; // matches bin/replay's MAX_ROLLOUT_TICKS
const DEATH_PAUSE_MS = 600; // hold the GAME OVER frame before looping again

// Form fields, in display order. `key` is the params key (or "seed"); `label`
// is the name the constant has in flappybot/environment.py.
const FIELDS = [
  { key: "seed", label: "seed", value: 424242, step: 1, integer: true },
  { key: "gravity", label: "GRAVITY", step: 0.001 },
  { key: "flapVel", label: "FLAP_VEL", step: 0.005 },
  { key: "offsetVel", label: "OFFSET_VEL", step: 0.001 },
  { key: "pipeWidth", label: "PIPE_WIDTH", step: 0.01, min: 0.001 },
  { key: "pipeSeparation", label: "PIPE_SEPARATION", step: 0.01, min: 0 },
  { key: "pipeGap", label: "PIPE_GAP", step: 0.01, min: 0.001 },
  { key: "pipeCount", label: "PIPE_COUNT", step: 1, integer: true, min: 1 },
  { key: "pipePadding", label: "PIPE_PADDING", step: 0.01, min: 0 },
];

const els = {
  form: document.getElementById("params"),
  canvas: document.getElementById("stage"),
  play: document.getElementById("play"),
  stop: document.getElementById("stop"),
  status: document.getElementById("status"),
  features: document.getElementById("features"),
  probs: document.getElementById("probs"),
  action: document.getElementById("action"),
};

const renderer = new FlappyRenderer(els.canvas);
let agent = null;

// --- form ------------------------------------------------------------------

function buildForm() {
  for (const field of FIELDS) {
    const wrapper = document.createElement("label");
    const name = document.createElement("span");
    name.textContent = field.label;
    const input = document.createElement("input");
    input.type = "number";
    input.id = `field-${field.key}`;
    input.step = String(field.step);
    input.value = String(
      field.key === "seed" ? field.value : DEFAULT_PARAMS[field.key],
    );
    wrapper.append(name, input);
    els.form.append(wrapper);
  }
}

/** Read + validate the form. Throws with the offending field named. */
function readForm() {
  const values = {};
  for (const field of FIELDS) {
    const raw = document.getElementById(`field-${field.key}`).value.trim();
    if (raw === "") throw new Error(`${field.label} is empty`);

    const value = Number(raw);
    if (!Number.isFinite(value)) throw new Error(`${field.label} is not a number`);
    if (field.integer && !Number.isInteger(value)) {
      throw new Error(`${field.label} must be a whole number`);
    }
    if (field.min !== undefined && value < field.min) {
      throw new Error(`${field.label} must be at least ${field.min}`);
    }
    values[field.key] = value;
  }

  const { seed, ...params } = values;
  return { seed, params };
}

// --- run loop --------------------------------------------------------------

let run = null; // { seed, params, state, ticks, timer, restartAt }

function startLoop() {
  let config;
  try {
    config = readForm();
  } catch (err) {
    setStatus(err.message, true);
    return;
  }

  stopLoop();
  run = {
    ...config,
    state: makeState(config.seed, config.params),
    ticks: 1,
    restartAt: null,
    timer: setInterval(tick, 1000 / FPS),
  };
  els.stop.disabled = false;
  setStatus(`playing seed ${config.seed} — edit a field and press Play to apply it`);
  draw(run.state);
}

function stopLoop() {
  if (run?.timer) clearInterval(run.timer);
  run = null;
  els.stop.disabled = true;
}

function tick() {
  // Holding the final frame after a death; restart once the pause elapses.
  if (run.restartAt !== null) {
    if (performance.now() >= run.restartAt) {
      run.state = makeState(run.seed, run.params);
      run.ticks = 1;
      run.restartAt = null;
      draw(run.state);
    }
    return;
  }

  let features;
  try {
    features = gameStateToFeatures(run.state, run.params);
  } catch (err) {
    stopLoop();
    setStatus(err.message, true);
    return;
  }

  const { probabilities } = agent.forward(features);
  const action = chooseAction(probabilities);
  showInternals(features, probabilities, action);

  run.state = step(run.state, action, run.params);
  run.ticks += 1;
  draw(run.state);

  if (run.state.gameOver || run.ticks > MAX_TICKS) {
    run.restartAt = performance.now() + DEATH_PAUSE_MS;
  }
}

function draw(state) {
  renderer.render(serialize(state));
}

// --- readouts --------------------------------------------------------------

function buildInternals() {
  for (const name of FEATURE_NAMES) {
    const row = document.createElement("div");
    row.className = "row";
    const label = document.createElement("span");
    label.textContent = name;
    const value = document.createElement("b");
    value.id = `feature-${name}`;
    value.textContent = "—";
    row.append(label, value);
    els.features.append(row);
  }

  for (const name of ["flap_prob", "no_flap_prob"]) {
    const row = document.createElement("div");
    row.className = "row";
    const label = document.createElement("span");
    label.textContent = name;
    const bar = document.createElement("i");
    bar.id = `bar-${name}`;
    const value = document.createElement("b");
    value.id = `prob-${name}`;
    value.textContent = "—";
    row.append(label, bar, value);
    els.probs.append(row);
  }
}

function showInternals(features, probabilities, action) {
  FEATURE_NAMES.forEach((name, i) => {
    document.getElementById(`feature-${name}`).textContent =
      features[i].toFixed(4);
  });

  const [flapProb, noFlapProb] = probabilities;
  for (const [name, value] of [
    ["flap_prob", flapProb],
    ["no_flap_prob", noFlapProb],
  ]) {
    document.getElementById(`prob-${name}`).textContent = value.toFixed(4);
    document.getElementById(`bar-${name}`).style.setProperty(
      "--fill",
      `${(value * 100).toFixed(1)}%`,
    );
  }

  els.action.textContent = action;
  els.action.dataset.action = action;
}

function setStatus(message, isError = false) {
  els.status.textContent = message;
  els.status.classList.toggle("error", isError);
}

// --- boot ------------------------------------------------------------------

buildForm();
buildInternals();
els.play.addEventListener("click", startLoop);
els.stop.addEventListener("click", () => {
  stopLoop();
  setStatus("stopped");
});

setStatus("loading weights.safetensors…");
try {
  agent = new FlappyAgent(await loadSafetensors(WEIGHTS_URL));
  els.play.disabled = false;
  setStatus("weights.safetensors loaded — press Play");
  draw(makeState(FIELDS[0].value, DEFAULT_PARAMS));
} catch (err) {
  setStatus(err.message, true);
}
