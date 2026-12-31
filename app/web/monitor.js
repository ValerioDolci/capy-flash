import { el, num } from "/util.js";
import { t } from "/i18n.js";

const series = [
  ["decode_tokens_per_second", "met_decode_tps", "tok/s"],
  ["prefill_tokens_per_second", "met_prefill_tps", "tok/s"],
  ["decode_step_ms", "mon_step", "ms"],
  ["prefix_hit_ratio", "mon_cache", "%"],
  ["draft_acceptance", "mon_draft", "%"],
  ["cpu_utilization", "CPU", "%"],
  ["running", "mon_running", ""],
  ["waiting", "mon_waiting", ""],
];
const finite = Number.isFinite;
const value = (n, unit = "", digits = 0) => finite(n) ? num(n, digits) + (unit ? " " + unit : "") : "—";
const ratio = (x) => finite(x) ? value(x * 100, "%", 1) : "—";
const memory = (x) => finite(x) ? value(x / 2 ** 30, "GiB", 1) : "—";
const label = (key) => key === "CPU" ? key : t(key);
const time = (unix) => new Date(unix * 1000).toLocaleTimeString(document.documentElement.lang, { hour12: false });
const text = (tag, content) => el(tag, null, content);
const field = (name, data) => el("div", "mon-field", text("span", name), text("b", data));
const select = (name, choices) => el("select", { "aria-label": name },
  choices.map(([id, title]) => el("option", { value: id }, title)));

function hardware(now) {
  const host = now.host || {};
  const cards = [el("section", "mon-device", text("h3", t("mon_host")),
    field("CPU", ratio(host.cpu_utilization)), field(t("mon_temp"), value(host.cpu_temperature_celsius, "°C")),
    field(t("mon_free"), memory(host.memory_available_bytes)), field(t("mon_rss"), memory(host.process_resident_bytes)))];
  for (const gpu of now.gpus || []) {
    const name = (gpu.name || "").replace(/^NVIDIA (GeForce )?/, "");
    const used = gpu.memory_used_bytes, total = gpu.memory_total_bytes;
    const vram = finite(used) && total > 0 ? num(used / 2 ** 30, 1) + " / " + memory(total) : memory(used);
    cards.push(el("section", "mon-device", text("h3", "GPU " + gpu.device + " · " + name),
      field(t("mon_load"), value(gpu.utilization_percent, "%")), field(t("mon_temp"), value(gpu.temperature_celsius, "°C")),
      field("VRAM", vram), field(t("mon_power"), value(gpu.power_watts, "W"))));
  }
  return el("div", "mon-hw", cards);
}

// The history cursor is per server process. A restart can reuse the previous sequence numbers.
function merge(previous, data) {
  const h = data.history;
  const count = h.t.length;
  const points = h.t.map((stamp, i) => [stamp, ...series.map(([key, , unit]) => {
    const n = h[key]?.[i];
    return finite(n) ? n * (unit === "%" ? 100 : 1) : null;
  })]);
  if (previous && (data.started !== previous.started || h.next !== previous.next + count)) return null;
  return { started: data.started, next: h.next, points: (previous?.points || []).concat(points).slice(-3600) };
}

function chart(metric, range) {
  const canvas = el("canvas", { tabindex: "0", role: "img" });
  const readout = el("span", "mon-value");
  const axis = el("div", "mon-axis");
  const box = el("section", "mon-plot", el("div", "mon-line", metric, readout, range), canvas, axis);
  let rows = [], cursor = null;
  let selected = 0, current = [];
  function paint() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const scale = window.devicePixelRatio || 1;
    canvas.width = width * scale;
    canvas.height = height * scale;
    const ctx = canvas.getContext("2d");
    ctx.scale(scale, scale);
    const colors = getComputedStyle(box);
    const column = Number(metric.value);
    const [, key, unit] = series[column];
    canvas.setAttribute("aria-label", label(key) + " · " + t("mon_inspect"));
    const cutoff = rows.length ? rows[rows.length - 1][0] - Number(range.value) : 0;
    const points = rows.filter(row => row[0] > cutoff);
    const values = points.map(row => row[column + 1]);
    const available = values.filter(finite);
    const peak = available.length ? Math.max(...available) : null;
    const max = unit === "%" ? 100 : Math.max(1, peak);
    const span = points.length ? points[points.length - 1][0] - points[0][0] : 0;
    const x = i => span > 0 ? (points[i][0] - points[0][0]) / span * (width - 6) + 3 : width / 2;
    const y = n => height - 4 - n / max * (height - 10);
    ctx.strokeStyle = colors.getPropertyValue("--line");
    ctx.fillStyle = ctx.strokeStyle;
    for (let i = 0; i <= 3; i++) ctx.fillRect(0, y(max * i / 3), width, 1);
    const color = colors.getPropertyValue("--speed");
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    values.forEach((v, i) => {
      if (!finite(v)) return;
      if (!finite(values[i - 1]) || points[i][0] - points[i - 1][0] > 2) ctx.moveTo(x(i), y(v));
      else ctx.lineTo(x(i), y(v));
      if (!finite(values[i - 1]) && !finite(values[i + 1])) {
        ctx.fillStyle = color;
        ctx.fillRect(x(i) - 2, y(v) - 2, 4, 4);
      }
    });
    ctx.stroke();
    if (!points.length) {
      current = [];
      readout.textContent = t("mon_empty");
      axis.replaceChildren();
      return;
    }
    const last = points.length - 1;
    let i = last;
    if (cursor != null) {
      const target = cursor * width;
      while (i > 0 && target < (x(i) + x(i - 1)) / 2) i--;
    }
    selected = i;
    current = points;
    if (cursor != null) {
      ctx.fillStyle = colors.getPropertyValue("--accent");
      ctx.fillRect(x(i), 0, 1, height);
      if (finite(values[i])) ctx.fillRect(x(i) - 3, y(values[i]) - 3, 7, 7);
    }
    readout.textContent = (cursor == null ? "" : time(points[i][0]) + " · ") + value(values[i], unit, unit === "" ? 0 : 1);
    axis.replaceChildren(text("span", time(points[0][0])), text("span", t("mon_peak") + " " +
      value(peak, unit, unit ? 1 : 0)), text("span", time(points[last][0])));
  }
  canvas.onpointermove = (e) => { cursor = Math.max(0, Math.min(1, e.offsetX / canvas.clientWidth)); paint(); };
  canvas.onpointerleave = canvas.onblur = () => { cursor = null; paint(); };
  canvas.onkeydown = (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    if (current.length < 2) return;
    const last = current.length - 1;
    const next = Math.max(0, Math.min(last, selected + (e.key === "ArrowLeft" ? -1 : 1)));
    const fraction = (current[next][0] - current[0][0]) / (current[last][0] - current[0][0]);
    cursor = (3 + fraction * (canvas.clientWidth - 6)) / canvas.clientWidth;
    paint();
  };
  range.onchange = metric.onchange = () => { cursor = null; paint(); };
  const observer = new ResizeObserver(paint);
  observer.observe(canvas);
  return { box, update(points) { rows = points; paint(); }, close() { observer.disconnect(); } };
}

async function readStats(since, signal) {
  const url = since == null ? "/api/stats" : "/api/stats?since=" + since;
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(response.status === 404 ? "unsupported" : "unavailable");
  const data = await response.json();
  if (!data?.now || !Array.isArray(data.history?.t) || !Number.isSafeInteger(data.history.next) ||
      !finite(data.time) || !finite(data.started)) throw new Error("unsupported");
  return data;
}

export function openMonitor() {
  const cadence = select(t("mon_refresh"), [[1,"1 s"], [2,"2 s"], [5,"5 s"], [10,"10 s"], [0,t("mon_pause")]]);
  cadence.value = "2";
  const metric = select(t("mon_metric"), series.map(([, key], i) => [i, label(key)]));
  const range = select(t("mon_range"), [[60,"1 min"], [300,"5 min"], [900,"15 min"], [3600,"1 h"]]);
  range.value = "300";
  const plot = chart(metric, range);
  const title = text("h2", t("mon_title"));
  const status = el("span", "mon-status");
  const summary = el("div", "mon-summary");
  const devices = el("div");
  const engine = el("div", "mon-engine");
  const body = el("div", "mon-body", summary, plot.box, devices, engine, el("span", "mon-status", t("mon_window")));
  const message = el("p", { class: "mon-message", role: "status" }, t("conn_checking"));
  const retry = el("button", { type: "button", class: "mon-retry", onclick: refresh }, t("retry"));
  const close = el("button", { type: "button", class: "mon-close", "aria-label": t("close"), onclick: () => dialog.close() }, "×");
  const dialog = el("dialog", { class: "monitor", "aria-label": t("mon_title") },
    el("header", "mon-line", title, status, cadence, close), message, retry, body);
  retry.hidden = body.hidden = true;
  let history = null, timer, request;
  dialog.onclick = (event) => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  };
  function show(data) {
    const now = data.now, rate = now.rates?.["10s"] || {};
    const recent = (data.finished || []).find(r => finite(r.ttft_seconds));
    const model = data.server?.model || "capy-flash";
    status.textContent = model + " · " + time(data.time);
    summary.replaceChildren(
      field(t("met_decode_tps"), value(rate.decode_tokens_per_second, "tok/s", 1)),
      field(t("met_prefill_tps"), value(rate.prefill_tokens_per_second, "tok/s")),
      field(t("mon_ttft"), value(recent?.ttft_seconds * 1000, "ms")),
      field(t("mon_running") + " / " + t("mon_waiting"), value(now.running) + " / " + value(now.waiting)));
    devices.replaceChildren(hardware(now));
    engine.replaceChildren(field(t("mon_cache"), ratio(rate.prefix_hit_ratio)),
      field(t("mon_draft"), ratio(rate.draft_acceptance)), field(t("mon_step"), value(finite(rate.decode_step_seconds) ? rate.decode_step_seconds * 1000 : null, "ms", 1)),
      field(t("mon_done"), value(now.requests?.done)));
    message.hidden = retry.hidden = true;
    body.hidden = false;
    plot.update(history.points);
  }
  function stop() {
    clearTimeout(timer);
    request?.abort();
    request = null;
  }
  async function refresh() {
    stop();
    if (!dialog.open || document.hidden) return;
    request = new AbortController();
    const { signal } = request;
    try {
      let data = await readStats(history?.next, signal);
      if (signal.aborted) return;
      let merged = merge(history, data);
      if (!merged) {
        data = await readStats(undefined, signal);
        if (signal.aborted) return;
        merged = merge(null, data);
      }
      history = merged;
      show(data);
    } catch (error) {
      if (signal.aborted) return;
      status.textContent = "";
      body.hidden = true;
      message.hidden = retry.hidden = false;
      message.textContent = t(error.message === "unsupported" ? "mon_unsupported" : "mon_failure");
      return;
    }
    if (dialog.open && Number(cadence.value)) timer = setTimeout(refresh, Number(cadence.value) * 1000);
  }
  function resume() {
    if (document.hidden || !Number(cadence.value)) {
      stop();
      if (body.hidden && !document.hidden) retry.hidden = false;
    }
    else refresh();
  }
  cadence.onchange = resume;
  document.addEventListener("visibilitychange", resume);
  dialog.onclose = () => {
    stop();
    document.removeEventListener("visibilitychange", resume);
    plot.close();
    dialog.remove();
  };
  document.body.append(dialog);
  dialog.showModal();
  refresh();
}
