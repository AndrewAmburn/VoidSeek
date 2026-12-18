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
  (aa[code.indexOf(model.sequence[i])] || "X") +
  (model.numbers ? model.numbers[i] : String(i + 1));
const triple = (p) => p.map((n) => n.toFixed(2)).join("  ");
const nameOf = (kind, i) =>
  kind === "contacts"
    ? label(i)
    : (kind === "centers" ? "Center " : "Token ") + (i + 1);
// The viewer exposes geometry, never a token-specific attribution.
let wallIndex = null;
let examplePath = false;
let viewOrigin;
let ranks;
let controlRanks;
const wallColors = { C: "#b0c4d8", N: "#7daaff", O: "#ff8e7e", S: "#ffdc72" };
function ordered(values) {
  return values.map((_, i) => i).sort((a, b) => values[b] - values[a] || a - b);
}
function inverse(ids) {
  const rank = new Array(ids.length);
  ids.forEach((i, j) => {
    rank[i] = j + 1;
  });
  return rank;
}
function setWall(index) {
  wallIndex = index;
  zoom = 1;
  const inWall = index !== null;
  document.querySelector(".legend").hidden = inWall;
  el("wallKey").hidden = !inWall;
  el("inspect").textContent = inWall ? "Back to chain" : "Inspect wall";
  if (inWall)
    el("wallName").textContent =
      "Token " + (index + 1) + "   ·   24 nearest heavy atoms";
  el("hover").hidden = true;
}
function wallLabel(i) {
  return label(model.atoms.residue[i]) + " · " + model.atoms.name[i];
}
function drawWall() {
  const q = model.tokens[wallIndex];
  const atoms = model.atoms;
  const ids = model.wall[wallIndex];
  const dmax = Math.max(
    ...ids.map((i) => Math.hypot(...atoms.xyz[i].map((v, j) => v - q[j]))),
  );
  viewOrigin = q;
  scale = (Math.min(width, height) * 0.32 * zoom) / (dmax + 0.5);
  points = ids
    .map((i) => {
      const [x, y, z] = project(atoms.xyz[i]);
      return { x, y, z, i, kind: "atom" };
    })
    .sort((a, b) => a.z - b.z);
  for (const { x, y, z, i } of points) {
    const r = Math.max(4, Math.min(24, scale * 0.45)) * (1 + (0.12 * z) / dmax);
    ctx.fillStyle = wallColors[atoms.element[i]] || "#c8a5fb";
    ctx.globalAlpha = 0.74 + (0.24 * z) / dmax;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.fill();
    ring(x, y, r, "#071525", 1.4);
    ctx.fillStyle = "#0e1722";
    ctx.textAlign = "center";
    ctx.font = "bold " + Math.min(13, r) + "px system-ui";
    if (r >= 8) ctx.fillText(atoms.element[i], x, y + r * 0.29);
  }
  ctx.globalAlpha = 1;
  const [x, y] = project(q);
  ctx.fillStyle = "#67efd6";
  ctx.beginPath();
  ctx.moveTo(x, y - 7);
  ctx.lineTo(x + 7, y);
  ctx.lineTo(x, y + 7);
  ctx.lineTo(x - 7, y);
  ctx.closePath();
  ctx.fill();
  ctx.lineWidth = 1.3;
  ctx.strokeStyle = "#071525";
  ctx.stroke();
}
function pinAtom(i) {
  const q = model.tokens[wallIndex];
  const distance = Math.hypot(...model.atoms.xyz[i].map((v, j) => v - q[j]));
  el("coords").textContent =
    wallLabel(i) + "   ·   " + distance.toFixed(2) + " Å from token";
}
function reset() {
  setWall(null);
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
  const [x, y, z] = p.map((v, i) => v - viewOrigin[i]);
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
  if (wallIndex !== null) return drawWall();
  viewOrigin = origin;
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
  if (mode !== "void" && focus?.kind === "tokens") {
    for (const i of model.incoming[focus.i]) {
      ring(trace[i][0], trace[i][1], size * 1.6 + 2, "#e7eefb", 1.1);
    }
  }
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
  const token = focus?.kind === "tokens";
  el("inspect").hidden = !token;
  el("edges").hidden = !(token || focus?.kind === "contacts");
  el("examplePath").hidden = !examplePath || Boolean(focus);
  el("clear").hidden = !focus;
  el("hint").textContent =
    wallIndex !== null
      ? "Drag to rotate · Select an atom for its distance"
      : token
        ? mode === "void"
          ? "Switch to Both to see residue neighbors"
          : "White rings mark the 16 nearest Cα atoms"
        : "Drag to rotate · Scroll to zoom · Pick a token";
  el("coords").textContent = focus
    ? nameOf(focus.kind, focus.i) +
      "  ·  " +
      (focus.kind === "contacts"
        ? "updated rank " +
          ranks[focus.i] +
          " · static rank " +
          controlRanks[focus.i] +
          " · logit " +
          model.logits[focus.i].toFixed(3)
        : triple(model[focus.kind][focus.i]) + " Å")
    : "";
}
function choose(kind, i, scroll = false) {
  if (kind === "atom") return pinAtom(i);
  if (wallIndex !== null) setWall(kind === "tokens" ? i : null);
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
  if (wallIndex !== null) setWall(null);
  mode = view;
  if (model) selectRow();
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
  if (tab !== key && wallIndex !== null) {
    setWall(null);
    focus = null;
    render();
  }
  tab = key;
  press("tabs", "tab", key);
  if (!model) return;
  const residues = tab === "contacts",
    ids = residues ? order : model[tab].map((_, i) => i);
  const compare = residues && el("compare").checked;
  el("compareRow").hidden = !residues;
  el("caption").textContent = compare
    ? "Residue · updated rank · static rank · gain. Positive gain means a better rank. Models were trained separately."
    : residues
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
    if (!compare) span(j + 1);
    if (compare) {
      row.className = "ranks";
      const gain = controlRanks[i] - ranks[i];
      span(label(i));
      span(ranks[i]);
      span(controlRanks[i]);
      span((gain > 0 ? "+" : "") + gain);
      row.lastElementChild.className =
        gain > 0 ? "gain" : gain < 0 ? "loss" : "";
      row.setAttribute(
        "aria-label",
        label(i) +
          ", updated rank " +
          ranks[i] +
          ", static rank " +
          controlRanks[i],
      );
    } else if (residues) {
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
// The two neighbor queries are directional. A residue can send to a token
// without receiving from it. Use actual model indices for both directions.
function showEdges() {
  if (!model || !focus || focus.kind === "centers") return;
  const i = focus.i;
  const token = focus.kind === "tokens";
  const kind = token ? "contacts" : "tokens";
  const src = token ? model.tokens[i] : model.xyz[i];
  const xyz = token ? model.xyz : model.tokens;
  const opposite = (lists) =>
    lists.flatMap((row, j) => (row.includes(i) ? [j] : []));
  const incoming = token ? model.incoming[i] : model.outgoing[i];
  const outgoing = token ? opposite(model.outgoing) : opposite(model.incoming);
  const demo = examplePath && token && i === 55;
  el("bridge").hidden = !demo;
  el("graphName").textContent = nameOf(focus.kind, i);
  el("graphNote").textContent = token
    ? "This token reads 16 residues. Each residue independently chooses its 10 nearest tokens."
    : "This residue reads 10 tokens. Each token independently chooses its 16 nearest residues.";
  function populate(side, ids, title, highlight) {
    const box = el(side + "Items");
    el(side + "Title").textContent = title + " · " + ids.length;
    box.replaceChildren();
    if (ids.length === 0) box.textContent = "No edges in this direction";
    const items = ids.map((j) => ({
      j, d: Math.hypot(...src.map((x, k) => x - xyz[j][k]))
    }));
    for (const { j, d } of items.sort((a, b) => a.d - b.d || a.j - b.j)) {
      const button = document.createElement("button");
      const name = document.createElement("b");
      name.textContent = nameOf(kind, j);
      const value = document.createElement("span");
      value.textContent = d.toFixed(2) + " Å";
      button.append(name, value);
      if (demo && j === highlight) button.className = "example";
      button.onclick = () => {
        el("neighbors").close();
        if (wallIndex !== null) setWall(null);
        showMode("both");
        choose(kind, j, true);
      };
      box.append(button);
    }
  }
  // The residue update is later than the token update. Keep the columns
  // in computational order in both views.
  populate("left", token ? incoming : outgoing, "Residue → token", 159);
  populate("right", token ? outgoing : incoming, "Token → residue", 271);
  el("neighbors").showModal();
}
el("edges").onclick = showEdges;
el("examplePath").onclick = () => {
  if (!examplePath || pending) return;
  showMode("both");
  choose("tokens", 55, true);
  showEdges();
};
let selection = null;
function closePicker() {
  selection = null;
  el("picker").hidden = true;
}
el("cancelChain").onclick = closePicker;
el("applyChain").onclick = () => {
  if (selection) run(selection.file, el("chain").value, selection.source);
};
async function run(file, chain, fileSource) {
  if (pending) return;
  el("error").hidden = true;
  pending = true;
  el("busy").hidden = false;
  try {
    const source = fileSource || (file ? el("origin").value : "predicted");
    if (!chain) closePicker();
    if (
      file &&
      (!file.name.toLowerCase().endsWith(".pdb") || file.size > 5242880)
    )
      throw Error("Use a single PDB file up to 5 MB.");
    const res = await fetch(file ? "/import" : "/demo", {
      method: "POST",
      headers: {
        "Content-Type": "text/plain",
        "X-Voidseek": "local",
        "X-Source": source,
        ...(chain ? { "X-Chain": chain } : {}),
      },
      body: file || "",
    });
    const data = await res.json();
    if (!res.ok) throw Error(data.error);
    if (data.choices) {
      selection = { file, source };
      el("chain").replaceChildren();
      const options = Object.entries(data.choices);
      let longest = 0;
      for (const [name, n] of options) {
        const blank = name === " ";
        const label = (blank ? "Blank" : name) + " · " + n + " Cα";
        const option = new Option(label, blank ? "_" : name);
        el("chain").add(option);
        option.disabled = n < 40 || n > 2500;
        if (!option.disabled && n > longest) {
          longest = n;
          option.selected = true;
        }
      }
      if (!longest) {
        closePicker();
        throw Error("No chain has 40–2,500 Cα positions.");
      }
      el("pickLabel").textContent =
        file.name +
        " · choose one chain (" +
        (source === "experimental" ? "experimental" : "predicted") +
        ")";
      el("picker").hidden = false;
      el("chain").focus();
      return;
    }
    closePicker();
    model = data;
    examplePath = !file && data.sequence[159] === "V" && data.sequence[271] === "I"
      && data.incoming[55]?.includes(159) && data.outgoing[271]?.includes(55);
    if (el("neighbors").open) el("neighbors").close();
    order = ordered(model.logits);
    ranks = inverse(order);
    controlRanks = inverse(ordered(model.static));
    shortlist = new Set(order.slice(0, 32));
    const shared = order
      .slice(0, 32)
      .filter((i) => controlRanks[i] <= 32).length;
    el("agreement").textContent = shared + " of 32 shared";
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
    viewOrigin = origin;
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
      " centers" +
      (model.chain ? "  ·  Chain " + (model.chain.trim() || "(blank)") : "");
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
          "rank,residue,aa,contact_logit,static_rank,static_logit,rank_gain,chain,pdb_residue",
          ...order.map((i, j) =>
            [
              j + 1,
              i + 1,
              model.sequence[i],
              model.logits[i],
              controlRanks[i],
              model.static[i],
              controlRanks[i] - ranks[i],
              model.chain || "A",
              model.numbers ? model.numbers[i] : i + 1,
            ].join(","),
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
el("compare").onchange = () => showTab("contacts");
el("inspect").onclick = () => {
  if (focus?.kind !== "tokens") return;
  setWall(wallIndex === null ? focus.i : null);
  selectRow();
  render();
};
el("clear").onclick = () => {
  if (wallIndex !== null) setWall(null);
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
    tip.textContent = p.kind === "atom" ? wallLabel(p.i) : nameOf(p.kind, p.i);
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
