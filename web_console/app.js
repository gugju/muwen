"use strict";
const el = id => document.getElementById(id);
const put = (id, value) => { el(id).textContent = value; };
const number = value => Number.isFinite(value) ? value.toFixed(4) : "—";
const labels = {ready:"等待启动", running:"训练中", queued:"排队中", stopping:"正在停止",
  stopped:"已停止", success:"已完成", failed:"训练失败", cancelled:"已取消", unconfirmed:"未确认",
  detect:"目标检测", segment:"实例分割"};
let token, state, timer, pending = false;

function plot() {
  if (!state) return;
  const canvas = el("curve");
  const w = canvas.clientWidth, h = canvas.clientHeight, scale = window.devicePixelRatio || 1;
  canvas.width = w * scale;
  canvas.height = h * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  ctx.font = "12px Consolas, monospace";
  ctx.fillStyle = "#ffffffbf";
  const rows = state.points.filter(row => Number.isFinite(row.map95));
  const start = rows[0]?.epoch ?? 1, end = Math.max(start + 1, rows.at(-1)?.epoch ?? 1);
  const x = epoch => 40 + (w - 58) * (epoch - start) / (end - start);
  const y = n => 12 + (h - 40) * (1 - n);
  ctx.strokeStyle = "#ffffff38";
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
  ctx.strokeStyle = ctx.fillStyle = "#8ef2dc";
  ctx.lineWidth = 2.5;
  for (const row of rows) ctx.lineTo(x(row.epoch), y(row.map95));
  ctx.stroke();
  const last = rows.at(-1);
  ctx.beginPath();
  ctx.arc(x(last.epoch), y(last.map95), 4.5, 0, Math.PI*2);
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
