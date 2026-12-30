"use strict";
const el = id => document.getElementById(id);
const put = (id, value) => { el(id).textContent = value; };
const number = value => Number.isFinite(value) ? value.toFixed(4) : "—";
const labels = {ready:"等待启动", running:"训练中", queued:"排队中", stopping:"正在停止",
  stopped:"已停止", success:"已完成", failed:"训练失败", cancelled:"已取消", unconfirmed:"未确认",
  detect:"目标检测", segment:"实例分割"};
let token, state, timer, pending = false;

const scheme = window.matchMedia("(prefers-color-scheme: light)");
let themes = {};
function applyTheme() {
  const name = el("theme").value;
  const resolved = name === "system" ? (scheme.matches ? "light" : "dark") : name;
  if (!themes[resolved]) return;
  for (const [key, color] of Object.entries(themes[resolved])) {
    if (key !== "label") document.documentElement.style.setProperty("--"+key, color);
  }
  document.documentElement.style.colorScheme = ["light","paper"].includes(resolved) ? "light" : "dark";
  plot();
}
async function initTheme() {
  themes = await (await fetch("/themes.json")).json();
  for (const [key, value] of Object.entries(themes)) el("theme").add(new Option(value.label, key));
  el("theme").add(new Option("跟随系统","system"));
  try {
    const saved = localStorage.getItem("yolo-theme");
    if (saved === "system" || Object.hasOwn(themes, saved)) el("theme").value = saved;
  } catch {}
  el("theme").onchange = () => {
    applyTheme();
    try { localStorage.setItem("yolo-theme", el("theme").value); } catch {}
  };
  scheme.addEventListener("change",applyTheme);
  applyTheme();
}
initTheme().catch(() => { el("theme").hidden = true; });
el("metric").onchange = plot;

function plot() {
  if (!state) return;
  const canvas = el("curve");
  const w = canvas.clientWidth, h = canvas.clientHeight, scale = window.devicePixelRatio || 1;
  canvas.width = w * scale;
  canvas.height = h * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  ctx.font = "12px Consolas, monospace";
  const css = getComputedStyle(document.documentElement);
  const key = el("metric").value;
  canvas.setAttribute("aria-label", "最近 500 轮的" + el("metric").selectedOptions[0].text + "曲线");
  ctx.fillStyle = css.getPropertyValue("--muted");
  const rows = state.points.filter(row => Number.isFinite(row[key]));
  const start = rows[0]?.epoch ?? 1, end = Math.max(start + 1, rows.at(-1)?.epoch ?? 1);
  const x = epoch => 40 + (w - 58) * (epoch - start) / (end - start);
  const y = n => 12 + (h - 40) * (1 - n);
  ctx.strokeStyle = css.getPropertyValue("--border");
  ctx.beginPath();
  for (let i = 0; i <= 4; i++) {
    ctx.moveTo(40, y(i/4)); ctx.lineTo(w-18, y(i/4));
    ctx.fillText((i/4).toFixed(2), 0, y(i/4)+4);
  }
  const steps = Math.min(5, end-start);
  for (let i = 0; i <= steps; i++) {
    const epoch = Math.round(start+(end-start)*i/steps);
    ctx.moveTo(x(epoch), 12); ctx.lineTo(x(epoch), y(0));
    if (rows.length && epoch <= rows.at(-1).epoch) ctx.fillText(epoch, x(epoch)-5, h-5);
  }
  ctx.stroke();
  if (!rows.length) {
    ctx.textAlign = "center";
    ctx.fillText("首轮验证结束后显示曲线", w/2+12, h/2-15);
    return;
  }
  ctx.beginPath();
  ctx.strokeStyle = ctx.fillStyle = css.getPropertyValue("--focus");
  ctx.lineWidth = 2.5;
  for (const row of rows) ctx.lineTo(x(row.epoch), y(row[key]));
  ctx.stroke();
  const last = rows.at(-1);
  ctx.beginPath();
  ctx.arc(x(last.epoch), y(last[key]), 4.5, 0, Math.PI*2);
  ctx.fill();
}

function render(data) {
  if (!state) el("epochs").value = Math.min(1000, data.epochs);
  state = data;
  el("panel").hidden = el("logout").hidden = false;
  el("login").hidden = true;
  for (const key of ["project","model","dataset"]) put(key, data[key]);
  put("shape", data.imgsz + " / " + data.batch);
  put("task", labels[data.task]);
  put("status", !data.canStart && !data.canStop && data.status !== "stopping" ?
      "主机忙碌" : labels[data.status]);
  const last = data.points.at(-1) || {};
  el("status").dataset.state = data.status;
  const resources = [last.device];
  if (Number.isFinite(last.gpu)) resources.push("GPU " + last.gpu + "%");
  if (Number.isFinite(last.memory)) resources.push("预留显存 " + last.memory + " GiB");
  if (last.epoch && data.status === "running" && Number.isFinite(last.seconds)) {
    resources.push("预计剩余 " + Math.max(0, Math.round((last.total-last.epoch)*last.seconds/last.epoch)) + " 秒");
  }
  put("device", resources.filter(Boolean).join("   ·   "));
  put("epoch", last.epoch ? "EPOCH  " + last.epoch + " / " + last.total : "EPOCH  —");
  for (const key of ["map95","map50","precision","recall"]) put(key, number(last[key]));
  plot();
  el("start").hidden = data.canStop;
  el("stop").hidden = !data.canStop;
  el("epochs").disabled = el("start").disabled = !data.canStart || pending;
  el("stop").disabled = pending;
  el("history").replaceChildren();
  for (const r of data.history) {
    const tr = el("history").insertRow();
    for (const cell of [r.time.replace("T"," "), r.model, labels[r.task], labels[r.status],
                        number(r.map50), number(r.map95)]) tr.insertCell().textContent = cell;
  }
}

async function request(path, body) {
  const options = {headers: {Authorization:"Bearer " + token}, signal:AbortSignal.timeout(5000)};
  if (body) {
    options.method = "POST";
    options.body = JSON.stringify(body);
    options.headers["Content-Type"] = "application/json";
  }
  const res = await fetch("/api/" + path, options);
  if (res.status === 401) throw Error("令牌无效，请从桌面端重新复制。");
  if (!res.ok) throw Error("主机状态已改变，请刷新页面后重试。");
  return res.json();
}

async function poll() {
  clearTimeout(timer);
  try {
    const data = await request("state");
    if (!pending) render(data);
    put("message", "");
    timer = setTimeout(poll, 1800);
  } catch (err) {
    put("message", err instanceof TypeError ? "连接中断，请检查主机服务后重新连接。" : err.message);
    el("login").hidden = false;
    el("panel").hidden = el("logout").hidden = true;
    token = state = null;
  }
}

async function send(action, args = {}) {
  if (pending || !state) return;
  pending = true;
  clearTimeout(timer);
  render(state);
  try {
    await request(action, {nonce:state.nonce, ...args});
  } catch (err) {
    put("message", "指令未确认，请检查主机状态。");
  } finally {
    timer = setTimeout(() => { pending = false; poll(); }, 800);
  }
}

el("login").onsubmit = e => {
  e.preventDefault();
  token = el("token").value.trim();
  el("token").value = "";
  poll();
};
el("logout").onclick = () => location.reload();
el("run").onsubmit = e => {
  e.preventDefault();
  if (state?.canStart) send("start", {epochs:Number(el("epochs").value)});
};
el("stop").onclick = () => {
  if (confirm("停止本次远程训练？")) send("stop");
};
window.addEventListener("resize", plot);
