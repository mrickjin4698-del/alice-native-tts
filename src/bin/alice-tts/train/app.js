"use strict";

const byId = id => document.getElementById(id);
const tabs = [...document.querySelectorAll('[role="tab"]')];
const historySelect = byId("history");
const dataset = byId("dataset");
const prepare = byId("prepare");
const monitor = byId("monitor");
const startButtons = [...document.querySelectorAll("form button[type=submit]"), byId("transcribe")];
const actions = {slice: "音频切片", transcribe: "自动转写", prepare: "数据准备", train: "模型训练"};
const nextActions = {slice: "标注切片", transcribe: "校对转写", prepare: "配置模型训练"};
const states = {running: "运行中", completed: "已完成", failed: "失败", cancelled: "已停止", interrupted: "已中断"};
const connectionStates = {connecting: "连接中", ready: "就绪", running: "运行中", disconnected: "连接中断"};
const stages = {
  slice: "切分录音", transcribe: "生成转写", validate: "检查标注",
  phonemes: "提取音素与 BERT", hubert: "提取 HuBERT 与音频",
  speaker: "提取说话人特征", semantic: "提取语义 token",
  verify: "检查训练数据", configure: "生成训练配置", sovits: "训练 SoVITS", gpt: "训练 GPT",
};
let selected = "";
let current = null;
let connection = "connecting";
let posting = false;
let previewJob = "";
let refreshVersion = 0;

function activateTab(tab, focusTarget) {
  for (const item of tabs) {
    const active = item === tab;
    item.setAttribute("aria-selected", String(active));
    item.tabIndex = active ? 0 : -1;
    byId(item.getAttribute("aria-controls")).hidden = !active;
  }
  if (focusTarget) focusTarget.focus();
}

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener("click", () => activateTab(tab));
  tab.addEventListener("keydown", event => {
    const destination = {
      ArrowRight: (index + 1) % tabs.length,
      ArrowLeft: (index + tabs.length - 1) % tabs.length,
      Home: 0, End: tabs.length - 1,
    }[event.key];
    if (destination === undefined) return;
    event.preventDefault();
    activateTab(tabs[destination], tabs[destination]);
  });
}
byId("skip-slice").addEventListener("click", () => activateTab(byId("tab-prepare"), byId("audio-dir")));

async function jsonRequest(path, body) {
  const init = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  };
  const response = await fetch(path, init);
  if (!response.ok) {
    const text = await response.text();
    let message = text;
    try { message = JSON.parse(text).error; } catch {}
    throw new Error(message || "请求失败 " + response.status);
  }
  const text = await response.text();
  return text ? JSON.parse(text) : null;
}

function setText(element, value) {
  if (element.textContent !== value) element.textContent = value;
}

function showError(error, source = "action") {
  const element = byId("error");
  element.hidden = !error;
  element.dataset.source = source;
  setText(element, error ? error.message : "");
}

function focusMonitorOnMobile() {
  if (window.matchMedia("(max-width: 760px)").matches) monitor.focus();
}

function updateButtons() {
  for (const button of startButtons) button.disabled = connection !== "ready" || posting;
  byId("start-train").disabled ||= !dataset.value;
  const hint = byId("dataset-hint");
  hint.hidden = !!dataset.value;
  setText(hint, dataset.options.length > 1 ? "先选择一个已准备的数据集。" : "完成数据准备后，即可在这里选择数据集。");
}

function setConnection(status) {
  connection = status;
  const state = byId("state");
  state.dataset.status = status;
  setText(state, connectionStates[status]);
  const offline = status === "disconnected" || status === "connecting";
  historySelect.disabled = offline || historySelect.options.length < 2;
  dataset.disabled = offline || dataset.options.length < 2;
  updateButtons();
}

function formatJob(job) {
  const date = new Date(job.created).toLocaleString("zh-CN", {hour12: false});
  return [actions[job.action], job.family, states[job.status], date].filter(Boolean).join(" · ");
}

function renderDetail(job) {
  const changed = current?.id !== job?.id;
  current = job;
  byId("job").hidden = !job;
  if (!job) return;
  const report = job.report || {};
  setText(byId("job-name"), [actions[job.action], job.family || report.family].filter(Boolean).join(" · "));
  const status = byId("job-status");
  status.dataset.status = job.status;
  setText(status, states[job.status] || job.status);
  const progress = job.progress || {};
  const sequence = (progress.completed || []).map(stage => stages[stage] || stage);
  if (progress.stage) sequence.push(stages[progress.stage] || progress.stage);
  setText(byId("progress"), sequence.join(" → ") || (job.status === "running" ? "等待阶段信息…" : "无阶段记录"));
  byId("failure").hidden = !job.message;
  setText(byId("failure"), job.message || "");
  byId("cancel").hidden = job.status !== "running";
  const output = byId("log");
  const following = changed || output.scrollHeight - output.scrollTop - output.clientHeight < 30;
  const log = job.log.replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, "").replace(/\r\n?/g, "\n");
  if (output.textContent !== log) {
    output.textContent = log;
    if (following) output.scrollTop = output.scrollHeight;
  }
  const next = byId("use-result");
  next.hidden = job.status !== "completed" || !nextActions[job.action] || !job.report;
  if (!next.hidden) setText(next, nextActions[job.action]);
  const artifacts = byId("artifacts");
  const caption = report.clip_count ? report.clip_count + " 段录音" : "";
  const paths = [report.audio_dir, report.labels_path, report.dataset, ...(report.sovits || []), ...(report.gpt || [])].filter(Boolean);
  const snapshot = JSON.stringify([caption, ...paths]);
  if (artifacts.dataset.snapshot !== snapshot) {
    artifacts.dataset.snapshot = snapshot;
    artifacts.replaceChildren();
    if (caption) artifacts.append(document.createTextNode(caption));
    for (const path of paths) {
      const code = document.createElement("code");
      code.textContent = path;
      artifacts.append(code);
    }
  }
  artifacts.hidden = !artifacts.childNodes.length;
}

async function refresh() {
  const version = ++refreshVersion;
  try {
    const listing = await jsonRequest("/api/jobs");
    if (version !== refreshVersion) return;
    const snapshot = JSON.stringify(listing.jobs);
    if (historySelect.dataset.snapshot !== snapshot) {
      historySelect.dataset.snapshot = snapshot;
      const chosen = dataset.value;
      const prepared = listing.jobs.filter(job => job.action === "prepare" && job.status === "completed");
      dataset.replaceChildren(new Option("选择已准备的数据", ""),
        ...prepared.map(job => new Option(formatJob(job), job.id)));
      if (prepared.some(job => job.id === chosen)) dataset.value = chosen;
      const placeholder = new Option(listing.jobs.length ? "选择任务" : "暂无任务", "");
      placeholder.disabled = true;
      historySelect.replaceChildren(placeholder, ...listing.jobs.map(job => new Option(formatJob(job), job.id)));
    }
    setText(byId("jobs-count"), String(listing.jobs.length));
    setText(byId("datasets-count"), String(dataset.options.length - 1));
    byId("job-empty").hidden = listing.jobs.length > 0;
    if (!listing.jobs.some(job => job.id === selected)) selected = listing.active || listing.jobs[0]?.id || "";
    historySelect.value = selected;
    if (current?.id !== selected) renderDetail(null);
    if (selected) {
      const job = await jsonRequest("/api/jobs/" + selected);
      if (version !== refreshVersion || job.id !== selected) return;
      renderDetail(job);
    }
    setConnection(listing.active ? "running" : "ready");
    if (byId("error").dataset.source === "refresh") showError(null);
  } catch (error) {
    if (version !== refreshVersion) return;
    setConnection("disconnected");
    showError(new Error("无法读取本机任务记录，将自动重试。" + (error.message || "")), "refresh");
    byId("job-empty").hidden = true;
    setText(byId("jobs-count"), "—");
    setText(byId("datasets-count"), "—");
    renderDetail(null);
  }
}

async function launch(spec) {
  if (posting || connection !== "ready") return;
  posting = true;
  updateButtons();
  showError(null);
  try {
    const result = await jsonRequest("/api/jobs", spec);
    selected = result.id;
    renderDetail(null);
    await refresh();
  } catch (error) {
    showError(error);
  } finally {
    posting = false;
    updateButtons();
    focusMonitorOnMobile();
  }
}

function formValues(form, numeric) {
  const values = Object.fromEntries(new FormData(form));
  for (const name of numeric) values[name] = Number(values[name]);
  return values;
}

byId("slice").addEventListener("submit", event => {
  event.preventDefault();
  launch({action: "slice", ...formValues(event.target, ["threshold", "min_length"])});
});
prepare.addEventListener("submit", event => {
  event.preventDefault();
  launch({action: "prepare", ...formValues(prepare, ["gpu"])});
});
byId("transcribe").addEventListener("click", () => {
  if (!byId("audio-dir").reportValidity()) return;
  launch({action: "transcribe", audio_dir: byId("audio-dir").value, language: byId("asr-language").value});
});
byId("train").addEventListener("submit", event => {
  event.preventDefault();
  const {gpu, dataset_id, ...options} = formValues(event.target, [
    "gpu", "sovits_epochs", "gpt_epochs", "sovits_batch", "gpt_batch", "save_interval",
  ]);
  options.dpo = event.target.elements.dpo.checked;
  launch({action: "train", gpu, dataset_id, options});
});

byId("label-file").addEventListener("change", async event => {
  const file = event.target.files[0];
  try {
    if (file && file.size > 4 * 1024 * 1024) throw new Error("标注文件不能超过 4 MiB");
    if (file) {
      byId("labels").value = await file.text();
      showError(null);
    }
  } catch (error) {
    showError(error);
    focusMonitorOnMobile();
  }
  event.target.value = "";
});
dataset.addEventListener("change", updateButtons);
historySelect.addEventListener("change", () => {
  selected = historySelect.value;
  renderDetail(null);
  refresh();
});
byId("cancel").addEventListener("click", async () => {
  const key = current?.id;
  if (!key || current.status !== "running") return;
  const cancel = byId("cancel");
  cancel.disabled = true;
  showError(null);
  try { await jsonRequest("/api/jobs/" + key + "/cancel", {}); await refresh(); }
  catch (error) { showError(error); }
  finally { cancel.disabled = false; }
});
byId("clip").addEventListener("change", () => {
  byId("clip-audio").src = "/api/jobs/" + previewJob + "/clips/" + byId("clip").value;
});

function clearStalePreview() {
  const preview = byId("preview");
  if (preview.hidden || preview.dataset.audioDir === byId("audio-dir").value) return;
  const audio = byId("clip-audio");
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  preview.hidden = true;
  previewJob = "";
}
byId("audio-dir").addEventListener("input", clearStalePreview);
byId("use-result").addEventListener("click", () => {
  if (!current?.report || current.status !== "completed") return;
  const report = current.report;
  if (current.action === "prepare") {
    dataset.value = current.id;
    updateButtons();
    activateTab(byId("tab-train"), byId("train").elements.namedItem("name"));
    return;
  }
  byId("audio-dir").value = report.audio_dir;
  byId("labels").value = report.labels;
  clearStalePreview();
  if (report.clips?.length) {
    previewJob = current.id;
    const clips = byId("clip");
    clips.replaceChildren(...report.clips.map((clip, index) =>
      new Option(clip.file + " · " + clip.seconds.toFixed(1) + "s · " + clip.source, index + 1)));
    clips.dispatchEvent(new Event("change"));
    byId("preview").dataset.audioDir = report.audio_dir;
    byId("preview").hidden = false;
  }
  activateTab(byId("tab-prepare"), byId("labels"));
});

async function poll() {
  await refresh();
  setTimeout(poll, connection === "running" ? 1300 : 3000);
}
setConnection("connecting");
poll();
