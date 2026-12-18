"use strict";
const el = (id) => document.getElementById(id);
const canvas = el("scene"),
  ctx = canvas.getContext("2d");
const code = "ARNDCQEGHILKMFPSTWYV";
const aa =
  "Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val".split(
    " ",
  );
let model,
  order,
  shortlist,
  focus,
  points = [],
  mode = "both",
  tab = "contacts";
let yaw,
  pitch,
  zoom,
  radius,
  origin,
  drag,
  rotation = false,
  pending = false;
let baseSize;
let width = 0,
  height = 0,
  scale = 1;
const label = (i) =>
  (aa[code.indexOf(model.sequence[i])] || "X") + String(i + 1);
const triple = (p) => p.map((n) => n.toFixed(2)).join("  ");
const nameOf = (kind, i) =>
  kind === "contacts"
    ? label(i)
    : (kind === "centers" ? "Center " : "Token ") + (i + 1);
function reset() {
  yaw = 0.64;
  pitch = -0.24;
  zoom = 1;
  focus = null;
  selectRow();
  render();
}
function resize() {
  width = canvas.clientWidth;
  height = canvas.clientHeight;
  const pixel = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = width * pixel;
  canvas.height = height * pixel;
  ctx.setTransform(pixel, 0, 0, pixel, 0, 0);
  render();
}
function project(p) {
  const [x, y, z] = p.map((v, i) => v - origin[i]);
  const u = x * Math.cos(yaw) + z * Math.sin(yaw),
    w = z * Math.cos(yaw) - x * Math.sin(yaw);
  return [
    width / 2 + scale * u,
    height / 2 - scale * (y * Math.cos(pitch) - w * Math.sin(pitch)),
    w * Math.cos(pitch) + y * Math.sin(pitch),
  ];
}
function ring(x, y, r, color, weight = 1.6) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.strokeStyle = color;
  ctx.lineWidth = weight;
  ctx.stroke();
}
function render() {
  ctx.clearRect(0, 0, width, height);
  if (!model || !width) return;
  // Fit the initial projected bounds. Keep scale fixed during rotation.
  const half = baseSize || [radius, radius];
  scale = Math.min((width * 0.45) / half[0], (height * 0.393) / half[1]) * zoom;
  const trace = model.xyz.map(project);
  points = [];
  if (mode !== "void") {
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    trace.forEach(([x, y, z], i) => {
      if (
        i > 0 &&
        Math.hypot(...model.xyz[i].map((v, j) => v - model.xyz[i - 1][j])) < 5
      ) {
        ctx.beginPath();
        ctx.moveTo(trace[i - 1][0], trace[i - 1][1]);
        ctx.lineTo(x, y);
        ctx.strokeStyle = "#829dbc";
        ctx.globalAlpha = Math.max(
          0.1,
          Math.min(0.88, 0.45 + (0.28 * z) / radius),
        );
        ctx.lineWidth = Math.max(1, Math.min(4, scale * 0.34));
        ctx.stroke();
      }
      points.push({ x, y, z, i, kind: "contacts" });
    });
  }
  if (mode !== "residue")
    model.tokens.forEach((p, i) => {
      const [x, y, z] = project(p);
      points.push({ x, y, z, i, kind: "tokens" });
    });
  const size = Math.max(1.5, Math.min(6, scale * 0.43));
  for (const { x, y, z, i, kind } of points.sort((a, b) => a.z - b.z)) {
    const highlight = kind === "contacts" && shortlist.has(i),
      token = kind === "tokens";
    const r =
      size *
      (highlight ? 1.55 : token ? 1.15 : 0.74) *
      Math.min(1.22, Math.max(0.75, 1 + (z / radius) * 0.16));
    ctx.globalAlpha = highlight
      ? 1
      : Math.max(0.18, Math.min(1, 0.72 + (0.38 * z) / radius));
    ctx.fillStyle = highlight ? "#ffb473" : token ? "#67efd6" : "#9aafc8";
    ctx.beginPath();
    if (token) {
      ctx.moveTo(x, y - r);
      ctx.lineTo(x + r, y);
      ctx.lineTo(x, y + r);
      ctx.lineTo(x - r, y);
      ctx.closePath();
    } else ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    if (highlight) ring(x, y, r + 0.5, "#462418", 0.85);
  }
  ctx.globalAlpha = 1;
  model.centers.forEach((p, i) => {
    const [x, y, z] = project(p);
    points.push({ x, y, z, i, kind: "centers" });
    ring(x, y, 10, "#100c25", 4);
    ring(x, y, 10, "#b19aff", 2);
    ctx.fillStyle = "#100c25";
    ctx.beginPath();
    ctx.arc(x, y, 8.8, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = "#e2d9ff";
    ctx.font = "bold 11px system-ui";
    ctx.textAlign = "center";
    ctx.fillText(i + 1, x, y + 4);
  });
  const pin =
    focus && points.find((p) => p.i === focus.i && p.kind === focus.kind);
  if (pin) {
    const { x, y, i, kind } = pin;
    const label = nameOf(kind, i);
    ring(x, y, 14, "#ffffff", 1.7);
    ctx.font = "600 13px system-ui";
    const w = ctx.measureText(label).width + 18;
    const left = Math.min(width - w - 4, Math.max(4, x - w / 2)),
      h = y < 50 ? y + 20 : y - 46;
    ctx.fillStyle = "#f3fbff";
    ctx.fillRect(left, h, w, 24);
    ctx.fillStyle = "#0d1522";
    ctx.fillText(label, left + w / 2, h + 16);
  }
}
function selectRow() {
  for (const row of el("list").children)
    row.classList.toggle(
      "selected",
      Boolean(focus && tab === focus.kind && Number(row.dataset.i) === focus.i),
    );
  el("coords").textContent = focus
    ? nameOf(focus.kind, focus.i) +
      "  ·  " +
      (focus.kind === "contacts"
        ? "logit " + model.logits[focus.i].toFixed(3)
        : triple(model[focus.kind][focus.i]) + " Å")
    : "";
}
function choose(kind, i, scroll = false) {
  focus = { kind, i };
  if (tab !== kind) showTab(kind);
  if (
    (mode === "void" && kind === "contacts") ||
    (mode === "residue" && kind === "tokens")
  )
    showMode("both");
  selectRow();
  render();
  if (scroll) {
    const row = el("list").querySelector(".selected");
    if (row)
      el("list").scrollTop =
        row.offsetTop - el("list").firstChild.offsetTop - 42;
  }
}
function press(id, name, active) {
  for (const btn of el(id).children)
    btn.setAttribute("aria-pressed", btn.dataset[name] === active);
}
function showMode(view) {
  mode = view;
  press("views", "view", mode);
  if (
    focus &&
    ((mode === "residue" && focus.kind === "tokens") ||
      (mode === "void" && focus.kind === "contacts"))
  ) {
    focus = null;
    selectRow();
  }
  render();
}
function showTab(key) {
  tab = key;
  press("tabs", "tab", key);
  if (!model) return;
  const residues = tab === "contacts",
    ids = residues ? order : model[tab].map((_, i) => i);
  el("caption").textContent = residues
    ? "Rank · residue · contact logit (not probability)"
    : tab === "centers"
      ? "Ranked predictions · x, y, z (Å)"
      : "Input positions · x, y, z (Å)";
  const list = el("list");
  list.replaceChildren();
  list.scrollTop = 0;
  const extent = Math.max(...model.logits.map(Math.abs)) || 1;
  ids.forEach((i, j) => {
    const row = document.createElement("button");
    row.dataset.i = i;
    function span(value) {
      const s = document.createElement("span");
      s.textContent = value;
      row.append(s);
    }
    span(j + 1);
    if (residues) {
      span(label(i));
      const bar = document.createElement("canvas");
      bar.width = 160;
      bar.height = 12;
      const c = bar.getContext("2d");
      c.fillStyle = "#29364a";
      c.fillRect(0, 4, 160, 4);
      c.fillStyle = shortlist.has(i) ? "#ffb473" : "#7993b2";
      c.fillRect(80, 2, (80 * model.logits[i]) / extent, 8);
      row.append(bar);
      span(model.logits[i].toFixed(2));
    } else {
      row.className = "points";
      span(triple(model[tab][i]));
    }
    row.onclick = () => choose(key, i);
    list.append(row);
  });
  selectRow();
}
async function run(file) {
  if (pending) return;
  el("error").hidden = true;
  pending = true;
  el("busy").hidden = false;
  try {
    const source = file ? el("origin").value : "predicted";
    if (
      file &&
      (!file.name.toLowerCase().endsWith(".pdb") || file.size > 5242880)
    )
      throw Error("Use a single PDB file up to 5 MB.");
    const res = await fetch(file ? "/predict" : "/demo", {
      method: "POST",
      headers: {
        "Content-Type": "text/plain",
        "X-VoidSeek": "local",
        "X-Source": source,
      },
      body: file || "",
    });
    const data = await res.json();
    if (!res.ok) throw Error(data.error);
    model = data;
    order = model.logits
      .map((_, i) => i)
      .sort((a, b) => model.logits[b] - model.logits[a]);
    shortlist = new Set(order.slice(0, 32));
    origin = [0, 1, 2].map(
      (i) => model.xyz.reduce((a, p) => a + p[i], 0) / model.xyz.length,
    );
    const radii = model.xyz
      .concat(model.tokens)
      .map((p) => Math.hypot(...p.map((v, i) => v - origin[i])))
      .sort((a, b) => a - b);
    radius = radii[Math.floor(0.9 * radii.length)];
    yaw = 0.64;
    pitch = -0.24;
    scale = 1;
    const initial = model.xyz.concat(model.tokens).map(project);
    baseSize = [width, height].map((size, i) =>
      Math.max(1, ...initial.map((p) => Math.abs(p[i] - size / 2))),
    );
    el("source").textContent = file
      ? source === "experimental"
        ? "EXPERIMENTAL · FIXED CONFIDENCE"
        : "PREDICTED STRUCTURE"
      : "VALIDATION EXAMPLE";
    el("protein").textContent = file ? file.name : "Q7WY78 · TagT";
    el("meta").textContent =
      model.xyz.length +
      " residues  ·  " +
      model.tokens.length +
      " tokens  ·  " +
      model.centers.length +
      " centers";
    reset();
    showMode("both");
    showTab("contacts");
  } catch (error) {
    el("error").textContent =
      error.message + (model ? " Previous result retained." : "");
    el("error").hidden = false;
  } finally {
    pending = false;
    el("busy").hidden = true;
  }
}
el("save").onclick = () => {
  if (!model) return;
  const rows =
    tab === "contacts"
      ? [
          "rank,residue,aa,contact_logit",
          ...order.map((i, j) =>
            [j + 1, i + 1, model.sequence[i], model.logits[i]].join(","),
          ),
        ]
      : ["x,y,z", ...model[tab].map((p) => p.join(","))];
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([rows.join("\n") + "\n"], { type: "text/csv" }),
  );
  link.download = "voidseek-" + tab + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};
const input = el("file"),
  drop = el("drop");
el("demo").onclick = () => run();
drop.onclick = () => input.click();
input.onchange = () => {
  if (input.files[0]) run(input.files[0]);
  input.value = "";
};
for (const type of ["dragover", "dragleave", "drop"])
  window.addEventListener(type, (e) => {
    e.preventDefault();
    drop.classList.toggle("active", type === "dragover");
    if (type === "drop" && e.dataTransfer.files[0])
      run(e.dataTransfer.files[0]);
  });
el("views").onclick = (e) => {
  if (e.target.dataset.view) showMode(e.target.dataset.view);
};
el("tabs").onclick = (e) => {
  if (e.target.dataset.tab) showTab(e.target.dataset.tab);
};
function magnify(f) {
  zoom = Math.max(0.3, Math.min(6, zoom * f));
  render();
}
el("in").onclick = () => magnify(1.25);
el("out").onclick = () => magnify(0.8);
el("reset").onclick = reset;
el("clear").onclick = () => {
  focus = null;
  selectRow();
  render();
};
function near(e) {
  let best,
    dist = 13;
  for (const p of points) {
    const d = Math.hypot(e.offsetX - p.x, e.offsetY - p.y);
    if (d <= dist) {
      best = p;
      dist = d;
    }
  }
  return best;
}
canvas.onpointerdown = (e) => {
  canvas.setPointerCapture(e.pointerId);
  drag = { x: e.clientX, y: e.clientY, move: 0 };
  el("hover").hidden = true;
};
canvas.onpointermove = (e) => {
  if (drag) {
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y;
    drag.move += Math.abs(dx) + Math.abs(dy);
    drag.x = e.clientX;
    drag.y = e.clientY;
    yaw += dx * 0.01;
    pitch += dy * 0.01;
    render();
    return;
  }
  const p = near(e),
    tip = el("hover");
  tip.hidden = !p;
  if (p) {
    tip.textContent = nameOf(p.kind, p.i);
    tip.style.left = Math.min(width - 115, e.offsetX + 15) + "px";
    tip.style.top = Math.max(0, e.offsetY - 45) + "px";
  }
};
canvas.onpointerleave = () => (el("hover").hidden = true);
canvas.onpointerup = (e) => {
  const p = near(e);
  if (p && drag && drag.move < 5) choose(p.kind, p.i, true);
  drag = null;
};
canvas.onpointercancel = () => {
  drag = null;
};
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    magnify(Math.exp(-0.001 * e.deltaY));
  },
  { passive: false },
);
canvas.onkeydown = (e) => {
  if (
    ![
      "Home",
      "ArrowUp",
      "ArrowDown",
      "ArrowLeft",
      "ArrowRight",
      "+",
      "=",
      "-",
    ].includes(e.key)
  )
    return;
  e.preventDefault();
  if (e.key === "Home") return reset();
  if (e.key.length === 1) return magnify(e.key === "-" ? 0.8 : 1.25);
  yaw += 0.1 * ((e.key === "ArrowRight") - (e.key === "ArrowLeft"));
  pitch += 0.1 * ((e.key === "ArrowDown") - (e.key === "ArrowUp"));
  render();
};
let frame;
function animate() {
  if (!drag) yaw += 0.005;
  render();
  frame = requestAnimationFrame(animate);
}
el("turn").onclick = () => {
  rotation = !rotation;
  el("turn").setAttribute("aria-pressed", rotation);
  if (rotation) animate();
  else cancelAnimationFrame(frame);
};
new ResizeObserver(resize).observe(canvas);
run();
