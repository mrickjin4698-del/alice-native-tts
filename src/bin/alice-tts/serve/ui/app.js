"use strict";

const model = document.getElementById("model");
const voice = document.getElementById("voice");
const activate = document.getElementById("activate");
const language = document.getElementById("language");
const expression = document.getElementById("expression");
const status = document.getElementById("status");
const generate = document.getElementById("generate");
const stop = document.getElementById("stop");
const result = document.getElementById("result");
const player = document.getElementById("player");
const download = document.getElementById("download");

let installed = { models: [], voices: [] };
let active = null;
let request = null;
let activating = false;
let objectUrl = null;

function updateControls() {
  const busy = activating || request !== null;
  model.disabled = busy || !installed.models.length;
  voice.disabled = busy || !installed.voices.length;
  activate.disabled = busy || !model.value || !voice.value
    || (active?.model === model.value && active.voice === voice.value);
  generate.disabled = busy || !active;
  stop.disabled = request === null;
}

async function fetchOk(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error?.message || response.statusText || "Request failed");
  }
  return response;
}

function post(path, body, signal) {
  return fetchOk(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

function fillVoices() {
  const voices = installed.voices.filter((entry) => entry.model === model.value);
  voice.replaceChildren(...voices.map((entry) => new Option(entry.id, entry.id)));
  const selected = installed.models.find((entry) => entry.id === model.value);
  voice.value = active?.model === model.value ? active.voice : selected?.default_voice || "";
  updateControls();
}

function applyActive(selection, info, device, profiles) {
  active = selection;
  model.value = selection.model;
  fillVoices();
  language.replaceChildren(
    new Option("Model default", ""),
    ...(info.languages || []).map((value) => new Option(value, value)),
  );
  const expressions = profiles || [];
  document.getElementById("expression-field").hidden = !expressions.length;
  expression.replaceChildren(new Option("Default", ""), ...expressions.map((id) => new Option(id, id)));
  document.getElementById("active").textContent =
    selection.model + " / " + selection.voice + " · " + device + " · " + info.sample_rate + " Hz";
  updateControls();
}

model.addEventListener("change", fillVoices);
voice.addEventListener("change", updateControls);
activate.addEventListener("click", async () => {
  activating = true;
  updateControls();
  status.textContent = "Loading model and voice…";
  try {
    const next = await (await post("/v1/models/activate", { model: model.value, voice: voice.value })).json();
    applyActive({ model: next.model, voice: next.voice }, next.info, next.device, next.expressions);
    status.textContent = "Ready";
  } catch (error) {
    status.textContent = error.message;
    try {
      const current = await (await fetchOk("/health")).json();
      applyActive(current.active, current.model, current.device, current.expressions);
    } catch {
      active = null;
      document.getElementById("active").textContent = "No model available";
    }
  } finally {
    activating = false;
    updateControls();
  }
});

stop.addEventListener("click", () => request?.abort());
document.getElementById("speech").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = document.getElementById("text").value.trim();
  if (!active || request || !input) return;
  request = new AbortController();
  updateControls();
  player.pause();
  status.textContent = "Generating audio…";
  try {
    const response = await post("/v1/audio/speech", {
      input, model: active.model, voice: active.voice,
      language: language.value || undefined, response_format: "wav",
      expression: expression.value ? { profile: expression.value } : undefined,
    }, request.signal);
    const audio = await response.blob();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(audio);
    player.src = objectUrl;
    download.href = objectUrl;
    result.hidden = false;
    status.textContent = "Audio ready";
  } catch (error) {
    status.textContent = request.signal.aborted ? "Stopped" : error.message;
  } finally {
    request = null;
    updateControls();
  }
});

async function connect() {
  try {
    const [models, voices, health] = await Promise.all(
      ["/v1/models", "/v1/voices", "/health"].map(async (path) => (await fetchOk(path)).json()),
    );
    installed = { models: models.data, voices: voices.data };
    model.replaceChildren(...installed.models.map((entry) => new Option(entry.id, entry.id)));
    applyActive(health.active, health.model, health.device, health.expressions);
  } catch (error) {
    document.getElementById("active").textContent = "Connection unavailable";
    status.textContent = error.message;
  }
}

connect();
