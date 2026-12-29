// ComfyUI-S: "Select Object" im Maskeneditor (wie in Photoshop).
// Klick auf ein Objekt oder Rechteck darum ziehen → das Objekt wird zur Maske. Weitere Klicks verfeinern:
// Klick = gehört dazu (grüner Punkt), Wahl-/Alt-Klick oder Rechtsklick = gehört nicht dazu (roter Punkt).
// Eingabe/Enter = übernehmen, Esc = verwerfen. Ein anderes Werkzeug wählen übernimmt ebenfalls.
// Nachbearbeitung im Browser (sofort, ohne neue Anfrage), in dieser Reihenfolge: Fill holes, größer/kleiner
// (Schritte von 2 px je 1024 px Bildseite), Kante glätten (Stufe 0–10, Radius = Stufe × lange Seite / 1024 Pixel).
// With no pending object, Smooth previews the whole mask. Apply records one history step.
// Grow and Shrink still change the whole mask immediately when there is no selection.
// Rückgängig/Wiederholen (Pfeile oben, ⌘Z / ⇧⌘Z): bei offener Auswahl Schritt für Schritt durch Klicks, Rechteck und
// Größer/Kleiner; sonst der Verlauf des Editors.
// Das Rechnen macht der Swift-Server mit SAM 2.1 (Core ML) oder, ab macOS 27 wählbar, mit Apples Vision-Objektauswahl
// (GenerateIterativeSegmentationRequest); siehe Sources/ComfySwiftServer/ObjectSelect.swift. Mit Apple zusätzlich:
// ⇧ gedrückt halten und ziehen = Kritzeln: mit breitem Pinsel über das Objekt malen.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { syncEyedropper, syncMaskControls } from "./mask_eyedropper.js";
import { bindMaskSliders } from "./mask_sliders.js";

const ICON =
  '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">' +
  '<rect x="3" y="3" width="13" height="13" rx="1.5" stroke-dasharray="2.6 2.2"/>' +
  '<path d="M12 12l8.5 3.2-3.6 1.4-1.4 3.6z" fill="currentColor"/></svg>';

const S = {
  active: false,
  points: [], // {x, y, label} in Bildpixeln
  box: null, // [x0, y0, x1, y1]
  strokes: [], // Kritzel-Linien (nur Apple), je [[x, y], …] in Bildpixeln
  base: null, // Maske vor der laufenden Auswahl (ImageData)
  whole: null, // Whole-mask preview, always recomputed from one immutable snapshot.
  wholeLevel: 0,
  mode: "add", // add | subtract
  encoding: null, // Promise der Bildanalyse
  encoded: new WeakMap(), // imgCanvas → {sam: {id, w, h}, apple: {…}}
  appleAvailable: false,
  appleDrag: "box",
  appleState: null, // ready | downloading | notReady | error
  seq: 0,
  predicting: false,
  applyWhenReady: false,
  drag: null,
  space: false,
  lastMask: null, // {raw, mask, w, h}: raw vom Server, mask nachbearbeitet
  grow: 0, // Schritte größer (+) / kleiner (−) für die offene Auswahl
  undo: [], // Zustände {points, box, strokes, grow} der offenen Auswahl
  redo: [],
  redoAfterDiscard: false, // letzter Schritt zurückgenommen → Auswahl weg, Wiederholen holt sie zurück
  ...loadOptions(), // fillHoles, smooth
};

function loadOptions() {
  let o = {};
  try { o = JSON.parse(localStorage.getItem("comfyswift.objsel") || "{}"); } catch {}
  return {
    fillHoles: o.fillHoles ?? true,
    smooth: Math.max(0, Math.min(10, Math.round(+(o.smooth ?? 2)) || 0)),
    engine: o.engine === "apple" ? "apple" : "sam",
  };
}
function saveOptions() {
  localStorage.setItem("comfyswift.objsel", JSON.stringify({ fillHoles: S.fillHoles, smooth: S.smooth, engine: S.engine }));
}
// gewähltes Modell, auf macOS < 27 immer SAM
const engine = () => (S.engine === "apple" && S.appleAvailable ? "apple" : "sam");

async function loadStatus() {
  try {
    const r = await api.fetchApi("/comfyswift/objectselect/status");
    const j = await r.json();
    S.appleAvailable = !!j.apple?.available;
    S.appleState = j.apple?.state || null;
  } catch {}
  updateButtons();
}

const store = () => document.getElementById("vue-app")?.__vue_app__?.config?.globalProperties?.$pinia?._s?.get("maskEditor");
const root = () => document.querySelector('[data-testid="mask-editor-root"]');

// ---------- Oberfläche ----------

function css() {
  if (document.getElementById("comfyswift-objsel-css")) return;
  const st = document.createElement("style");
  st.id = "comfyswift-objsel-css";
  st.textContent = `
  .comfyswift-objsel-panel {
    display:flex;flex-direction:column;align-items:stretch;gap:12px;
    color:inherit;font-size:12px;text-align:left;line-height:1.35
  }
  [data-testid="mask-editor-root"] .comfyswift-objsel-panel h3 {margin:3px 0 0;text-align:left}
  .comfyswift-objsel-panel p.help {margin:0;line-height:1.4;opacity:.72;font-size:11.5px}
  .comfyswift-objsel-sec {display:grid;grid-template-columns:1fr;gap:5px}
  .comfyswift-objsel-sec .cap, .comfyswift-objsel-opt .name {
    text-align:left;font-size:12px;font-weight:500;opacity:.8
  }
  .comfyswift-objsel-panel button {
    appearance:none;cursor:pointer;min-width:0;height:27px;font-size:12px;line-height:1.2;
    border:1px solid var(--cs-edge);border-radius:6px;color:inherit;background:var(--cs-fill)
  }
  .comfyswift-objsel-panel button:enabled:hover {box-shadow:inset 0 0 0 1px var(--cs-edge)}
  .comfyswift-objsel-panel button:disabled {opacity:.46;cursor:default}
  .comfyswift-objsel-seg,.comfyswift-objsel-step,.comfyswift-objsel-actions {
    display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px
  }
  .comfyswift-objsel-seg {
    border-radius:8px;gap:2px;background:var(--cs-fill);padding:2px
  }
  .comfyswift-objsel-seg button {height:24px;padding:0 3px;background:none;border-color:transparent}
  .comfyswift-objsel-seg button.on {
    background:color-mix(in srgb,currentColor 15%,transparent);border-color:var(--cs-edge);
    font-weight:600;box-shadow:0 1px 3px #0002
  }
  .comfyswift-objsel-edge {border-top:1px solid var(--cs-edge);padding-top:10px;gap:8px}
  .comfyswift-objsel-opt {display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:12px}
  .comfyswift-objsel-opt .val {font-variant-numeric:tabular-nums}
  .comfyswift-objsel-opt .grow {opacity:.8;text-align:right}
  .comfyswift-objsel-opt:has(input[type=range]) {display:grid;grid-template-columns:1fr auto;gap:1px}
  .comfyswift-objsel-opt input[type=range] {grid-area:2/1/3/3}
  .comfyswift-objsel-actions {border-top:1px solid var(--cs-edge);padding-top:11px}
  .comfyswift-objsel-actions [data-act=apply] {background:var(--cs-active);color:white;font-weight:600}
  .comfyswift-objsel-status {font-size:11.5px;line-height:1.35;opacity:.76;overflow-wrap:anywhere}
  .comfyswift-objsel-status:empty {display:none}
  .comfyswift-objsel-status.err {color:#f87171;opacity:1}
  @media(max-height:820px) {
    .comfyswift-objsel-panel {gap:8px}
    .comfyswift-objsel-edge {padding-top:7px;gap:5px}
  }
  .comfyswift-objsel-panel:not(.apple) .comfyswift-objsel-engine{display:none}
  .comfyswift-objsel-panel.engine-apple .only-sam,
  .comfyswift-objsel-panel:not(.engine-apple) .only-apple{display:none}
  html.comfyswift-objsel-on .maskEditor_sidePanel{display:none!important}
  html:not(.comfyswift-objsel-on) .comfyswift-objsel-panel{display:none}
  #comfyswift-objsel-overlay{position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none;z-index:2147483000}
  `;
  document.head.appendChild(st);
}

function injectUI() {
  const r = root();
  if (!r) return;
  css();
  const st = store();
  if (st && !stopHistoryWatch) {
    // Brush strokes change the canvas pixels without changing the DOM.
    const vue = document.getElementById("vue-app")?._vnode?.component?.proxy;
    stopHistoryWatch = vue?.$watch?.(() => [st.canUndo, st.canRedo], syncHeaderArrows);
    stopToolWatch = vue?.$watch?.(() => [st.currentTool, st.activeLayer, st.maskOpacity, st.rgbColor], () => syncMaskControls(r, st), { flush: "post" });
  }
  const firstTool = r.querySelector('[data-testid="tool-button"]');
  if (firstTool && !r.querySelector(".comfyswift-objsel-btn")) {
    const btn = firstTool.cloneNode(true);
    btn.classList.add("comfyswift-objsel-btn");
    btn.classList.remove("maskEditor_toolPanelContainerSelected");
    btn.removeAttribute("data-tool");
    btn.dataset.testid = "objsel-button";
    btn.title = "Select an object by clicking or dragging a box. Option-click to exclude an area.";
    const iconBox = btn.firstElementChild;
    if (iconBox) iconBox.innerHTML = ICON;
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      S.active ? deactivate(true) : activate();
    });
    firstTool.parentElement.appendChild(btn);
  }
  const side = r.querySelector(".maskEditor_sidePanel");
  if (side && !r.querySelector(".comfyswift-objsel-panel")) {
    const p = document.createElement("div");
    p.className = "comfyswift-objsel-panel";
    p.innerHTML = `
      <h3>Select Object</h3>
      <div class="comfyswift-objsel-sec comfyswift-objsel-engine">
        <div class="cap">Model</div>
        <div class="comfyswift-objsel-seg">
          <button data-engine="sam" title="Segment Anything 2.1 (Meta) using Core ML">SAM 2.1</button>
          <button data-engine="apple" title="Apple Vision object selection on macOS 27, including brush strokes">Apple</button>
        </div>
      </div>
      <div class="comfyswift-objsel-sec only-apple">
        <div class="cap">Drag to select</div>
        <div class="comfyswift-objsel-seg">
          <button data-drag="box" title="Drag a tight rectangle around the object">Rectangle</button>
          <button data-drag="brush" title="Paint over the inside of the object">Brush</button>
        </div>
      </div>
      <div class="comfyswift-objsel-sec">
        <div class="cap">Selection mode</div>
        <div class="comfyswift-objsel-seg">
          <button data-mode="add" class="on" title="Add the object to the mask">+ Add</button>
          <button data-mode="subtract" title="Remove the object from the mask">− Subtract</button>
        </div>
      </div>
      <p class="help">Click to include. Option-click or right-click to exclude.<span class="only-sam"> Drag to draw a box.</span><span class="only-apple"> Shift-drag to brush.</span></p>
      <div class="comfyswift-objsel-sec comfyswift-objsel-edge">
        <h3>Refine Edges</h3>
        <label class="comfyswift-objsel-opt" title="Include areas completely enclosed by the object">
          <span class="name">Fill holes</span><input type="checkbox" data-opt="fill">
        </label>
        <label class="comfyswift-objsel-opt" title="Smooth the selection or the whole mask. Keeps painted opacities. Set to 0 to restore the starting contour.">
          <span class="name">Smooth</span><input type="range" data-opt="smooth" min="0" max="10" step="1"><span class="val" data-val="smooth"></span>
        </label>
        <div class="comfyswift-objsel-opt" title="Grow or shrink the selection, or the whole mask if nothing is selected">
          <span class="name">Size</span><span class="val grow" data-val="grow"></span>
        </div>
        <div class="comfyswift-objsel-step" title="Grow or shrink the selection, or the whole mask if nothing is selected">
          <button data-grow="-1">− Shrink</button><button data-grow="1">+ Grow</button>
        </div>
      </div>
      <div class="comfyswift-objsel-actions">
        <button data-act="apply" title="Enter">Apply ⏎</button>
        <button data-act="discard" title="Esc">Discard</button>
      </div>
      <div class="comfyswift-objsel-status" role="status"></div>`;
    p.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      if (b.dataset.mode) {
        S.mode = b.dataset.mode;
        updateButtons();
        if (S.lastMask) paint(S.lastMask);
      } else if (b.dataset.drag) {
        S.appleDrag = b.dataset.drag;
        updateButtons();
      } else if (b.dataset.engine) {
        if (S.engine === b.dataset.engine) return;
        S.engine = b.dataset.engine;
        saveOptions();
        if (engine() === "sam") S.strokes = []; // Kritzeln kann nur Apple
        updateButtons();
        drawOverlay();
        if (S.base) predict(); // offene Auswahl mit dem anderen Modell neu rechnen
        else ensureEncoded().catch((e) => status(String(e.message || e), true));
      } else if (b.dataset.grow) growStep(+b.dataset.grow);
      else if (b.dataset.act === "apply") applySelection();
      else if (b.dataset.act === "discard") discard();
    });
    const fill = p.querySelector('[data-opt="fill"]'), smooth = p.querySelector('[data-opt="smooth"]');
    fill.checked = S.fillHoles;
    smooth.value = S.base ? S.smooth : S.wholeLevel;
    fill.addEventListener("change", () => {
      S.fillHoles = fill.checked;
      saveOptions();
      if (S.base) refreshRefined();
    });
    smooth.addEventListener("input", () => {
      const level = Number(smooth.value);
      if (S.base) {
        S.smooth = level;
        saveOptions();
      } else {
        previewWhole(level);
      }
      updateButtons();
      refreshRefined();
    });
    // Tasten im Regler nicht an den Editor weitergeben (Pfeile ändern den Wert)
    smooth.addEventListener("keydown", (e) => e.stopPropagation());
    side.parentElement.insertBefore(p, side);
    loadStatus();
  }
  updateButtons();
}

function status(text, err = false) {
  const el = root()?.querySelector(".comfyswift-objsel-status");
  if (!el) return;
  el.textContent = text || "";
  el.classList.toggle("err", !!err);
}

function updateButtons() {
  const r = root();
  if (!r) return;
  const pending = !!S.base;
  const q = (sel) => r.querySelector(".comfyswift-objsel-panel " + sel);
  const panel = r.querySelector(".comfyswift-objsel-panel");
  panel?.classList.toggle("apple", S.appleAvailable);
  panel?.classList.toggle("engine-apple", engine() === "apple");
  panel?.querySelectorAll("[data-engine], [data-mode], [data-drag]").forEach(b => {
    const on = b.dataset.engine === engine() || b.dataset.mode === S.mode || b.dataset.drag === S.appleDrag;
    b.classList.toggle("on", on);
    b.setAttribute("aria-pressed", String(on));
  });
  q('[data-act="apply"]')?.toggleAttribute("disabled", !pending && !S.whole);
  q('[data-act="discard"]')?.toggleAttribute("disabled", !pending && !S.whole);
  const level = pending ? S.smooth : S.wholeLevel;
  const slider = q('[data-opt="smooth"]');
  if (slider && +slider.value !== level) slider.value = level;
  const v = q('[data-val="smooth"]'), label = level ? String(level) : "off";
  if (v && v.textContent !== label) v.textContent = label;
  const g = q('[data-val="grow"]'), c = store()?.maskCanvas;
  const size = !pending ? "Whole mask" : S.grow && c ? `${S.grow > 0 ? "+" : "−"}${Math.abs(growPx(c.width, c.height))} px` : "Selection";
  if (g && g.textContent !== size) g.textContent = size;
  q('[data-grow="-1"]')?.toggleAttribute("disabled", pending && S.grow <= -GROW_MAX);
  q('[data-grow="1"]')?.toggleAttribute("disabled", pending && S.grow >= GROW_MAX);
  syncHeaderArrows();
}

// ---------- Pfeile oben (Rückgängig / Wiederholen) ----------

function headerArrows() {
  const r = root(), dlg = r?.closest('[role="dialog"]') || r?.parentElement?.parentElement;
  if (!dlg) return [];
  const btns = [...dlg.querySelectorAll("button")].filter((b) => !r.contains(b));
  const undo = btns.find((b) => /^(undo|rückgängig)/i.test(b.title)) || btns[0];
  const redo = btns.find((b) => /^(redo|wiederholen)/i.test(b.title)) || btns[1];
  return [undo, redo];
}

// Leave native buttons usable if the host no longer exposes the Vue watcher.
let stopHistoryWatch;
let stopToolWatch;
function syncHeaderArrows() {
  const [u, rd] = headerArrows(), st = store();
  if (!u || !rd || !st) return;
  const ours = S.active && (S.base || S.whole || S.redoAfterDiscard);
  u.disabled = !!stopHistoryWatch && !ours && !st.canUndo;
  rd.disabled = !!S.whole || (!!stopHistoryWatch && !(ours && S.redo.length) && !st.canRedo);
}

function snapshot() {
  return { points: S.points.map((p) => ({ ...p })), box: S.box && [...S.box], strokes: S.strokes.map((l) => l.map((q) => [...q])), grow: S.grow };
}

function pushUndo() {
  S.undo.push(snapshot());
  S.redo = [];
  S.redoAfterDiscard = false;
}

function restore(snap) {
  const promptChanged = JSON.stringify([S.points, S.box, S.strokes]) !== JSON.stringify([snap.points, snap.box, snap.strokes]);
  S.points = snap.points;
  S.box = snap.box;
  S.strokes = snap.strokes;
  S.grow = snap.grow;
  updateButtons();
  if (promptChanged) predict();
  else refreshRefined();
}

// true = selbst erledigt, false = der Editor macht weiter
function undoStep() {
  if (!S.active || !S.base || !S.undo.length) return false;
  S.redo.push(snapshot());
  const snap = S.undo.pop();
  if (!snap.points.length && !snap.box && !snap.strokes.length) {
    // erster Schritt zurück → Auswahl weg; Wiederholen holt sie zurück
    const redo = S.redo;
    discard("Selection undone.");
    S.redo = redo;
    S.redoAfterDiscard = true;
    syncHeaderArrows();
    return true;
  }
  restore(snap);
  status("Step undone.");
  return true;
}

function redoStep() {
  if (!S.active || !S.redo.length || !(S.base || S.redoAfterDiscard)) return false;
  if (!S.base) startPending();
  S.redoAfterDiscard = false;
  S.undo.push(snapshot());
  restore(S.redo.pop());
  status("Step redone.");
  return true;
}

function markToolButtons() {
  const r = root(), st = store();
  if (!r) return;
  r.querySelector(".comfyswift-objsel-btn")?.classList.toggle("maskEditor_toolPanelContainerSelected", S.active);
  r.querySelectorAll('[data-testid="tool-button"]').forEach((b) =>
    b.classList.toggle("maskEditor_toolPanelContainerSelected", !S.active && b.dataset.tool === st?.currentTool),
  );
}

// ---------- Overlay (Punkte und Rechteck) ----------

let overlay = null, raf = 0;
function ensureOverlay() {
  if (overlay) return overlay;
  overlay = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  overlay.id = "comfyswift-objsel-overlay";
  document.body.appendChild(overlay);
  const loop = () => {
    drawOverlay();
    raf = S.active ? requestAnimationFrame(loop) : 0;
  };
  raf = requestAnimationFrame(loop);
  return overlay;
}
function removeOverlay() {
  cancelAnimationFrame(raf);
  raf = 0;
  overlay?.remove();
  overlay = null;
}
function toScreen(x, y) {
  const c = store()?.maskCanvas;
  const r = c.getBoundingClientRect();
  return [r.left + (x / c.width) * r.width, r.top + (y / c.height) * r.height];
}
function toImage(cx, cy) {
  const c = store()?.maskCanvas;
  const r = c.getBoundingClientRect();
  return [((cx - r.left) / r.width) * c.width, ((cy - r.top) / r.height) * c.height];
}
function drawOverlay() {
  if (!overlay || !store()?.maskCanvas) return;
  let s = "";
  const rect = (b, dashed) => {
    const [x0, y0] = toScreen(Math.min(b[0], b[2]), Math.min(b[1], b[3]));
    const [x1, y1] = toScreen(Math.max(b[0], b[2]), Math.max(b[1], b[3]));
    s += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="none" stroke="#fff" stroke-width="1.5" ${dashed ? 'stroke-dasharray="5 4"' : ""}/>`;
    s += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="none" stroke="#000" stroke-opacity=".5" stroke-width="1.5" stroke-dasharray="5 4" stroke-dashoffset="4.5"/>`;
  };
  if (S.box) rect(S.box, true);
  if (S.drag?.box) rect(S.drag.box, true);
  // Kritzeln: breiter Pinsel (1/14 der langen Bildseite, wie der Server ihn an Apple gibt)
  const c = store().maskCanvas, cr = c.getBoundingClientRect();
  const bw = Math.max(8, Math.max(c.width, c.height) / 14) * (cr.width / c.width);
  for (const l of S.drag?.stroke ? [...S.strokes, S.drag.stroke] : S.strokes) {
    const d = l.map(([x, y], i) => { const [sx, sy] = toScreen(x, y); return `${i ? "L" : "M"}${sx} ${sy}`; }).join("") + (l.length === 1 ? "h0.1" : "");
    s += `<path d="${d}" fill="none" stroke="#22c55e" stroke-opacity=".35" stroke-width="${bw}" stroke-linecap="round" stroke-linejoin="round"/>`;
    s += `<path d="${d}" fill="none" stroke="#22c55e" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>`;
  }
  for (const p of S.points) {
    const [x, y] = toScreen(p.x, p.y);
    const col = p.label ? "#22c55e" : "#ef4444";
    s += `<circle cx="${x}" cy="${y}" r="7" fill="${col}" stroke="#fff" stroke-width="2"/>`;
    s += `<path d="M${x - 3.5} ${y}h7${p.label ? `M${x} ${y - 3.5}v7` : ""}" stroke="#fff" stroke-width="2"/>`;
  }
  if (s !== overlay.__last) overlay.innerHTML = overlay.__last = s;
}

// ---------- Server ----------

const encoding = {}; // laufende Bildanalyse je Modell
async function ensureEncoded() {
  const st = store();
  const img = st?.imgCanvas;
  if (!img?.width) throw new Error("No image in the editor.");
  const eng = engine();
  let byEngine = S.encoded.get(img);
  if (!byEngine) S.encoded.set(img, (byEngine = {}));
  const known = byEngine[eng];
  if (known && known.w === img.width && known.h === img.height) return known.id;
  if (!encoding[eng]) {
    encoding[eng] = (async () => {
      status(eng === "apple" ? "Passing image to Apple Vision…" : "Analyzing image…");
      const blob = await new Promise((res) => img.toBlob(res, "image/jpeg", 0.95));
      const r = await api.fetchApi(`/comfyswift/objectselect/encode?engine=${eng}`, { method: "POST", body: blob });
      if (!r.ok) throw new Error(await r.text());
      const j = await r.json();
      byEngine[eng] = { id: j.id, w: img.width, h: img.height };
      status(eng === "apple" ? "Ready (Apple)." : `Ready (analysis took ${j.seconds.toFixed(1)} s).`);
      return j.id;
    })().finally(() => (encoding[eng] = null));
  }
  return encoding[eng];
}

async function predict() {
  const seq = ++S.seq;
  S.predicting = false;
  S.applyWhenReady = false;
  if (!S.points.length && !S.box && !S.strokes.length) {
    restoreBase();
    return;
  }
  S.predicting = true;
  try {
    const eng = engine();
    const id = await ensureEncoded();
    if (seq !== S.seq || !S.active) return;
    let waiting = 0;
    if (eng === "apple" && S.appleState !== "ready") {
      // beim ersten Mal lädt macOS das Modell; Status zeigen, solange es dauert
      waiting = setTimeout(async function poll() {
        await loadStatus();
        if (seq !== S.seq) return;
        status(S.appleState === "ready" ? "Finding object…" : "Loading Apple model for the first time…");
        if (S.appleState !== "ready") waiting = setTimeout(poll, 1500);
      }, 700);
    }
    status("Finding object…");
    const body = {
      id, engine: eng, points: S.points.map((p) => [p.x, p.y]), labels: S.points.map((p) => p.label), box: S.box,
      strokes: eng === "apple" ? S.strokes : [],
    };
    const r = await api.fetchApi("/comfyswift/objectselect/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).finally(() => clearTimeout(waiting));
    if (eng === "apple") S.appleState = "ready";
    if (!r.ok) {
      if (r.status === 400 && /no longer in memory/.test(await r.clone().text())) S.encoded = new WeakMap();
      throw new Error(await r.text());
    }
    const w = +r.headers.get("X-Mask-Width"), h = +r.headers.get("X-Mask-Height");
    const mask = new Uint8Array(await r.arrayBuffer());
    if (seq !== S.seq || !S.active) return; // inzwischen neuer Klick
    S.predicting = false;
    S.lastMask = { raw: mask, mask: refine(mask, w, h), w, h };
    paint(S.lastMask);
    if (S.applyWhenReady) return commit();
    status(`Object found (${eng === "apple" ? "Apple, " : ""}${Math.round(+r.headers.get("X-Mask-Seconds") * 1000)} ms). Press Enter to apply.`);
  } catch (e) {
    if (seq === S.seq) {
      S.predicting = false;
      S.applyWhenReady = false;
      status(String(e.message || e), true);
    }
  }
}

// ---------- Nachbearbeitung ----------

// Coalesce dragging, but finish pending work synchronously before Apply or Save.
let refineRaf = 0;
function refreshRefined() {
  if (!refineRaf && (S.whole || S.base)) refineRaf = requestAnimationFrame(flushRefined);
}

function cancelRefine() {
  if (refineRaf) cancelAnimationFrame(refineRaf);
  refineRaf = 0;
}

function flushRefined() {
  if (!refineRaf) return;
  cancelRefine();
  if (S.whole) return paintWhole();
  const m = S.lastMask;
  if (!m || !S.base) return;
  m.mask = refine(m.raw, m.w, m.h);
  paint(m);
  status("Edge adjusted. Press Enter to apply.");
}

function smoothRadius(level, w, h) {
  return level ? Math.max(1, Math.round(level * Math.max(w, h) / 1024)) : 0;
}

function previewWhole(level) {
  const st = store();
  if (!st?.maskCtx) return;
  S.wholeLevel = level;
  if (!level && S.whole) {
    restoreWhole();
    status("Original contour restored.");
    return;
  }
  if (S.whole) return;
  const canvas = st.maskCanvas;
  const base = st.maskCtx.getImageData(0, 0, canvas.width, canvas.height);
  const alpha = new Uint8Array(canvas.width * canvas.height);
  for (let i = 0; i < alpha.length; i++) alpha[i] = base.data[i * 4 + 3];
  if (!alpha.some(Boolean)) {
    // On a blank canvas the slider still sets the default for the next object.
    S.smooth = level;
    saveOptions();
    status("The mask is empty. Smooth will apply to the next selection.");
    return;
  }
  if (level) S.whole = { canvas, base, alpha, changed: false };
}

function restoreWhole() {
  cancelRefine();
  const st = store();
  if (S.whole && st?.maskCanvas === S.whole.canvas) st.maskCtx.putImageData(S.whole.base, 0, 0);
  S.whole = null;
  S.wholeLevel = 0;
}

function paintWhole() {
  const st = store();
  const { canvas, base, alpha } = S.whole;
  const { width: w, height: h } = base;
  if (st?.maskCanvas !== canvas || canvas.width !== w || canvas.height !== h) return reset();
  const radius = smoothRadius(S.wholeLevel, w, h);
  const contour = smoothCropped(alpha, w, h, radius);
  const out = new ImageData(new Uint8ClampedArray(base.data), w, h);
  const col = st.maskColor || { r: 0, g: 0, b: 0 };
  let changed = false;
  for (let i = 0, j = 0; i < alpha.length; i++, j += 4) {
    // The binary filter decides membership only. Surviving pixels keep their
    // exact alpha, even on faint brush strokes and within gradients.
    if (!!contour[i] === !!alpha[i]) continue;
    changed = true;
    if (!contour[i]) out.data[j + 3] = 0;
    else {
      out.data[j] = col.r; out.data[j + 1] = col.g; out.data[j + 2] = col.b;
      out.data[j + 3] = nearbyAlpha(alpha, w, h, i, 2 * radius);
    }
  }
  st.maskCtx.putImageData(out, 0, 0);
  S.whole.changed = changed;
  status(changed ? "Whole mask smoothed. Press Enter to apply." : "No contour changes at this setting.");
}

// Only newly filled notches need an opacity. Look outwards for a painted
// neighbour inside the support of the two box passes, including diagonals.
function nearbyAlpha(src, w, h, i, limit) {
  const x = i % w, y = Math.floor(i / w);
  for (let r = 1; r <= limit; r++) {
    for (let d = 0; d <= r; d++) {
      for (const k of d ? [d, -d] : [0]) {
        if (x + k >= 0 && x + k < w) {
          if (y >= r && src[i - r * w + k]) return src[i - r * w + k];
          if (y + r < h && src[i + r * w + k]) return src[i + r * w + k];
        }
        if (y + k >= 0 && y + k < h) {
          if (x >= r && src[i + k * w - r]) return src[i + k * w - r];
          if (x + r < w && src[i + k * w + r]) return src[i + k * w + r];
        }
      }
    }
  }
  return 0;
}

// Ergebnis je Rohmaske und Einstellung gemerkt (Hin- und Herschalten kostet nichts)
const refined = new WeakMap(); // raw → Map("fill/r" → mask)
function refine(raw, w, h) {
  const r = smoothRadius(S.smooth, w, h);
  const g = growPx(w, h);
  const key = `${S.fillHoles ? 1 : 0}/${g}/${r}`;
  let cache = refined.get(raw);
  if (!cache) refined.set(raw, (cache = new Map()));
  if (cache.has(key)) return cache.get(key);
  let m = raw;
  if (S.fillHoles) m = fillHoles(m, w, h);
  if (g) m = growMask(m, w, h, g);
  if (r > 0) m = smoothCropped(m, w, h, r);
  cache.set(key, m);
  return m;
}

// ---------- Größer / Kleiner ----------

const GROW_MAX = 20; // Schritte, je 2 px bei 1024 px → ±40 px
const growUnit = (w, h) => 2 * Math.max(1, Math.round(Math.max(w, h) / 1024));
const growPx = (w, h) => S.grow * growUnit(w, h);

function growStep(dir) {
  if (S.whole) commit();
  const st = store();
  if (!st?.maskCtx) return;
  if (S.base) {
    const next = Math.max(-GROW_MAX, Math.min(GROW_MAX, S.grow + dir));
    if (next === S.grow) return;
    pushUndo();
    S.grow = next;
    updateButtons();
    refreshRefined();
    return;
  }
  // keine offene Auswahl: ganze Maske, ein Schritt im Verlauf des Editors
  const c = st.maskCanvas, w = c.width, h = c.height;
  const t0 = performance.now();
  const img = st.maskCtx.getImageData(0, 0, w, h), d = img.data;
  const bin = new Uint8Array(w * h);
  let any = false;
  for (let i = 0, j = 3; i < bin.length; i++, j += 4) if (d[j] >= 128) { bin[i] = 255; any = true; }
  if (!any) return status("The mask is empty.");
  const px = dir * growUnit(w, h);
  const out = growMask(bin, w, h, px);
  const col = st.maskColor || { r: 0, g: 0, b: 0 };
  for (let i = 0, j = 0; i < bin.length; i++, j += 4) {
    if (out[i] && !bin[i]) { d[j] = col.r; d[j + 1] = col.g; d[j + 2] = col.b; d[j + 3] = 255; }
    else if (!out[i] && bin[i]) d[j + 3] = 0;
  }
  st.maskCtx.putImageData(img, 0, 0);
  st.canvasHistory.saveState();
  S.redoAfterDiscard = false;
  S.redo = [];
  updateButtons();
  status(`${px > 0 ? "Expanded" : "Shrank"} the whole mask by ${Math.abs(px)} px (${Math.round(performance.now() - t0)} ms).`);
}

// px > 0: alles, was höchstens px vom Objekt entfernt ist, kommt dazu; px < 0: alles, was höchstens |px| vom
// Hintergrund entfernt ist, fällt weg (der Bildrand zählt nicht als Hintergrund). Abstand nach Chamfer-Verfahren
// mit Schritten 1, √2 und √5: fast kreisrunde Ecken, zwei Durchläufe, nur im Bereich um das Objekt.
function growMask(src, w, h, px) {
  if (!px) return src;
  const grow = px > 0, n = Math.abs(px);
  return cropApply(src, w, h, grow ? n + 2 : 1, (m, cw, ch) => {
    const d = chamfer(m, cw, ch, grow, n + 1);
    const out = new Uint8Array(cw * ch);
    for (let i = 0; i < out.length; i++) out[i] = grow ? (m[i] || d[i] <= n ? 255 : 0) : m[i] && d[i] > n ? 255 : 0;
    return out;
  });
}

// Abstand jedes Pixels zum nächsten Objekt- (toObject) bzw. Hintergrundpixel, gekappt bei limit
function chamfer(m, w, h, toObject, limit) {
  const d = new Float32Array(w * h);
  for (let i = 0; i < d.length; i++) d[i] = !m[i] === !toObject ? 0 : limit;
  const A = 1, B = Math.SQRT2, C = Math.sqrt(5);
  for (let y = 0; y < h; y++) {
    for (let x = 0, i = y * w; x < w; x++, i++) {
      let v = d[i];
      if (v === 0) continue;
      if (x > 0) v = Math.min(v, d[i - 1] + A);
      if (y > 0) {
        const u = i - w;
        v = Math.min(v, d[u] + A);
        if (x > 0) v = Math.min(v, d[u - 1] + B);
        if (x < w - 1) v = Math.min(v, d[u + 1] + B);
        if (x > 1) v = Math.min(v, d[u - 2] + C);
        if (x < w - 2) v = Math.min(v, d[u + 2] + C);
        if (y > 1) {
          if (x > 0) v = Math.min(v, d[u - w - 1] + C);
          if (x < w - 1) v = Math.min(v, d[u - w + 1] + C);
        }
      }
      d[i] = v;
    }
  }
  for (let y = h - 1; y >= 0; y--) {
    for (let x = w - 1, i = y * w + x; x >= 0; x--, i--) {
      let v = d[i];
      if (v === 0) continue;
      if (x < w - 1) v = Math.min(v, d[i + 1] + A);
      if (y < h - 1) {
        const u = i + w;
        v = Math.min(v, d[u] + A);
        if (x < w - 1) v = Math.min(v, d[u + 1] + B);
        if (x > 0) v = Math.min(v, d[u - 1] + B);
        if (x < w - 2) v = Math.min(v, d[u + 2] + C);
        if (x > 1) v = Math.min(v, d[u - 2] + C);
        if (y < h - 2) {
          if (x < w - 1) v = Math.min(v, d[u + w + 1] + C);
          if (x > 0) v = Math.min(v, d[u + w - 1] + C);
        }
      }
      d[i] = v;
    }
  }
  return d;
}

// fn nur auf dem Ausschnitt um das Objekt (± pad) ausführen; außerhalb bleibt alles leer
function cropApply(src, w, h, pad, fn) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0, i = 0; y < h; y++) {
    for (let x = 0; x < w; x++, i++) {
      if (src[i]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; y1 = y; }
    }
  }
  if (x1 < 0) return src;
  x0 = Math.max(0, x0 - pad); y0 = Math.max(0, y0 - pad);
  x1 = Math.min(w - 1, x1 + pad); y1 = Math.min(h - 1, y1 + pad);
  const cw = x1 - x0 + 1, ch = y1 - y0 + 1;
  const crop = new Uint8Array(cw * ch);
  for (let y = 0; y < ch; y++) crop.set(src.subarray((y0 + y) * w + x0, (y0 + y) * w + x0 + cw), y * cw);
  const res = fn(crop, cw, ch);
  const out = new Uint8Array(w * h);
  for (let y = 0; y < ch; y++) out.set(res.subarray(y * cw, y * cw + cw), (y0 + y) * w + x0);
  return out;
}

// ---------- Fill holes / Glätten ----------

// Hintergrund, der vom Bildrand aus erreichbar ist, bleibt frei; alles andere (eingeschlossene Löcher) wird Objekt.
function fillHoles(src, w, h) {
  const out = new Uint8Array(w * h).fill(255);
  const stack = new Int32Array(w * h);
  let n = 0;
  const seed = (i) => {
    if (!src[i] && out[i]) { out[i] = 0; stack[n++] = i; }
  };
  for (let x = 0; x < w; x++) { seed(x); seed((h - 1) * w + x); }
  for (let y = 0; y < h; y++) { seed(y * w); seed(y * w + w - 1); }
  while (n) {
    const i = stack[--n], x = i % w;
    if (x > 0) seed(i - 1);
    if (x < w - 1) seed(i + 1);
    if (i >= w) seed(i - w);
    if (i < w * h - w) seed(i + w);
  }
  return out;
}

// Weichzeichnen (zweimal Box-Filter je Richtung ≈ Gauß) und wieder bei 50 % schneiden: runde Kanten, Krümel und
// feine Fransen verschwinden, die Größe des Objekts bleibt.
// Nur der Bereich um das Objekt (± 2 Radien) wird geglättet: außerhalb bleibt alles leer, das spart bei kleinen
// Objekten fast die ganze Rechenzeit.
function smoothCropped(src, w, h, r) {
  return cropApply(src, w, h, 2 * r + 1, (m, cw, ch) => smoothMask(m, cw, ch, r));
}

function smoothMask(src, w, h, r) {
  const n = w * h, k = 2 * r + 1;
  let a = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = src[i] ? 1 : 0;
  const line = new Float32Array(Math.max(w, h) + 2 * r + 1); // Zeile mit wiederholtem Rand, spart Abfragen
  const pass = (from, to, len, count, step, lineStep) => {
    for (let l = 0; l < count; l++) {
      const o = l * lineStep;
      const first = from[o], last = from[o + (len - 1) * step];
      for (let i = 0; i < r; i++) line[i] = first;
      for (let i = 0, j = o; i < len; i++, j += step) line[r + i] = from[j];
      for (let i = r + len; i < len + 2 * r + 1; i++) line[i] = last;
      let sum = 0;
      for (let i = 0; i < k; i++) sum += line[i];
      for (let i = 0, j = o; i < len; i++, j += step) {
        to[j] = sum / k;
        sum += line[i + k] - line[i];
      }
    }
  };
  for (let t = 0; t < 2; t++) {
    pass(a, b, w, h, 1, w); // Zeilen
    pass(b, a, h, w, w, 1); // Spalten
  }
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = a[i] >= 0.5 ? 255 : 0;
  return out;
}

// ---------- Maske ----------

function startPending() {
  if (S.whole) commit();
  const st = store();
  if (S.base || !st?.maskCtx) return;
  const c = st.maskCanvas;
  S.base = st.maskCtx.getImageData(0, 0, c.width, c.height);
}

function paint({ mask, w, h }) {
  const st = store();
  if (!S.base || !st?.maskCtx) return;
  if (w !== S.base.width || h !== S.base.height) {
    status("The image size changed. Click again.", true);
    return;
  }
  const out = new ImageData(new Uint8ClampedArray(S.base.data), w, h);
  const d = out.data, col = st.maskColor || { r: 0, g: 0, b: 0 };
  const add = S.mode === "add";
  for (let i = 0, j = 0; i < mask.length; i++, j += 4) {
    if (!mask[i]) continue;
    if (add) {
      d[j] = col.r; d[j + 1] = col.g; d[j + 2] = col.b; d[j + 3] = 255;
    } else d[j + 3] = 0;
  }
  st.maskCtx.putImageData(out, 0, 0);
}

function restoreBase() {
  const st = store();
  if (S.base && st?.maskCtx) st.maskCtx.putImageData(S.base, 0, 0);
  S.lastMask = null;
}

function applySelection() {
  if (S.predicting) {
    S.applyWhenReady = true;
    status("Waiting for the object selection…");
    return;
  }
  commit();
}

function commit() {
  const st = store();
  flushRefined();
  if ((S.base && S.lastMask) || S.whole?.changed) st?.canvasHistory.saveState();
  else if (S.base) restoreBase();
  reset();
  status(S.active ? "Applied. Click the next object." : "");
}

function discard(text = "Discarded.") {
  if (S.whole) restoreWhole();
  else restoreBase();
  reset();
  status(text);
}

function reset() {
  cancelRefine();
  S.whole = null;
  S.wholeLevel = 0;
  S.base = null;
  S.points = [];
  S.box = null;
  S.strokes = [];
  S.grow = 0;
  S.undo = [];
  S.redo = [];
  S.redoAfterDiscard = false;
  S.lastMask = null;
  S.seq++;
  S.predicting = false;
  S.applyWhenReady = false;
  updateButtons();
}

// ---------- Werkzeug an/aus ----------

function activate() {
  const st = store();
  if (!st?.maskCtx || !st.maskCanvas?.width || !st.maskCanvas.height) return;
  if (st.activeLayer !== "mask") root()?.querySelector('[data-layer="mask"]')?.click();
  // An empty canvas still offers the remembered setting for the first object.
  const canvas = st.maskCanvas;
  const pixels = st.maskCtx.getImageData(0, 0, canvas.width, canvas.height).data;
  let painted = false;
  for (let i = 3; i < pixels.length; i += 4) {
    if (pixels[i]) { painted = true; break; }
  }
  S.wholeLevel = painted ? 0 : S.smooth;
  S.active = true;
  document.documentElement.classList.add("comfyswift-objsel-on");
  st.brushVisible = false;
  if (st.pointerZone) st.pointerZone.style.cursor = "crosshair";
  markToolButtons();
  ensureOverlay();
  updateButtons();
  // Editing existing contours is local. Delay model loading until an object click.
  if (painted) status("Smooth adjusts the whole mask. Click an object to start a selection.");
  else loadStatus().then(() => ensureEncoded()).catch((e) => status(String(e.message || e), true));
}

function deactivate(keep) {
  if (!S.active) return;
  if (keep) commit();
  else discard();
  S.active = false;
  S.drag = null;
  document.documentElement.classList.remove("comfyswift-objsel-on");
  removeOverlay();
  const st = store();
  if (st) st.brushVisible = true;
  setTimeout(markToolButtons, 0);
}

// ---------- Maus und Tasten ----------

function inPointerZone(e) {
  const pz = store()?.pointerZone;
  return pz && (e.target === pz || pz.contains(e.target));
}

window.addEventListener(
  "pointerdown",
  (e) => {
    if (!S.active || !inPointerZone(e) || S.space || e.pointerType === "touch") return;
    if (e.button !== 0 && e.button !== 2) return; // mittlere Taste: verschieben wie gewohnt
    e.stopImmediatePropagation();
    e.preventDefault();
    const [x, y] = toImage(e.clientX, e.clientY);
    S.drag = { sx: e.clientX, sy: e.clientY, x, y, neg: e.button === 2 || e.altKey, box: null,
      scribble: engine() === "apple" && e.button === 0 && !e.altKey && (e.shiftKey || S.appleDrag === "brush"), stroke: null };
  },
  true,
);
window.addEventListener(
  "pointermove",
  (e) => {
    if (!S.active) return;
    const st = store();
    if (inPointerZone(e) && st) {
      st.brushVisible = false;
      if (st.pointerZone && !S.space) st.pointerZone.style.cursor = "crosshair";
    }
    if (!S.drag) return;
    e.stopImmediatePropagation();
    if (S.drag.scribble) {
      if (!S.drag.stroke && Math.hypot(e.clientX - S.drag.sx, e.clientY - S.drag.sy) < 4) return;
      const [x, y] = toImage(e.clientX, e.clientY);
      const l = (S.drag.stroke ||= [[S.drag.x, S.drag.y]]), q = l[l.length - 1];
      if (Math.hypot(x - q[0], y - q[1]) >= 2) l.push([x, y]);
    } else if (!S.drag.neg && Math.hypot(e.clientX - S.drag.sx, e.clientY - S.drag.sy) > 6) {
      const [x, y] = toImage(e.clientX, e.clientY);
      S.drag.box = [S.drag.x, S.drag.y, x, y];
    }
  },
  true,
);
window.addEventListener(
  "pointerup",
  (e) => {
    if (!S.active || !S.drag) return;
    e.stopImmediatePropagation();
    const d = S.drag;
    S.drag = null;
    const c = store()?.maskCanvas;
    if (!c) return;
    const clamp = (v, m) => Math.max(0, Math.min(m - 1, v));
    // A click remains a corrective point even when the brush is selected.
    if (!d.stroke) d.scribble = false;
    if (d.box && (clamp(d.box[2], c.width) === clamp(d.x, c.width) ||
                  clamp(d.box[3], c.height) === clamp(d.y, c.height))) d.box = null;
    if (!d.box && !d.scribble) {
      if (d.x < 0 || d.y < 0 || d.x >= c.width || d.y >= c.height) return;
      if (engine() === "apple") {
        if (d.neg && !S.box && !S.strokes.length && !S.points.length)
          return status("Select the object before excluding areas.", true);
        // Vision accepts 11 corrections after a box and 13 after a brush or initial point.
        if (S.points.length >= (S.box ? 11 : S.strokes.length ? 13 : 14))
          return status("Point limit reached. Apply or discard this selection first.", true);
      }
    }
    startPending();
    pushUndo();
    if (d.scribble) {
      // Kritzeln (Apple): Linien sammeln, ersetzen Rechteck und Punkte als Ausgangspunkt
      const l = (d.stroke || [[d.x, d.y]]).map(([x, y]) => [clamp(x, c.width), clamp(y, c.height)]);
      S.strokes = [...S.strokes, l];
      S.box = null;
      S.points = [];
    } else if (d.box) {
      // neues Rechteck = neue Auswahl
      const b = d.box;
      S.box = [clamp(b[0], c.width), clamp(b[1], c.height), clamp(b[2], c.width), clamp(b[3], c.height)];
      S.points = [];
      S.strokes = [];
    } else {
      S.points.push({ x: d.x, y: d.y, label: d.neg ? 0 : 1 });
    }
    updateButtons();
    predict();
  },
  true,
);
window.addEventListener(
  "keydown",
  (e) => {
    if (e.key === " ") S.space = true;
    if (!S.active) return;
    if (e.key === "Enter") {
      e.preventDefault();
      e.stopImmediatePropagation();
      applySelection();
    } else if (e.key === "Escape" && (S.base || S.whole)) {
      e.preventDefault();
      e.stopImmediatePropagation();
      discard();
    } else if ((e.metaKey || e.ctrlKey) && (e.key.toLowerCase() === "z" || e.key.toLowerCase() === "y")) {
      if (S.whole) commit();
      // offene Auswahl: Schritt für Schritt; sonst macht der Editor weiter
      const redo = e.key.toLowerCase() === "y" || e.shiftKey;
      if (redo ? redoStep() : undoStep()) {
        e.preventDefault();
        e.stopImmediatePropagation();
      } else editorHistoryUsed();
    }
  },
  true,
);
window.addEventListener("keyup", (e) => {
  if (e.key === " ") S.space = false;
}, true);
// anderes Werkzeug gewählt → Auswahl übernehmen, Werkzeug aus; Pfeile oben → Schritte der offenen Auswahl
window.addEventListener(
  "click",
  (e) => {
    if (!S.active) return;
    if (e.target.closest?.('[data-testid="tool-button"], [data-layer="rgb"]')) return deactivate(true);
    const b = e.target.closest?.("button");
    if (!b) return;
    const [u, rd] = headerArrows();
    // Header edits and Save read the canvas immediately. Treat an uncommitted
    // whole-mask preview as one edit before the editor handles the button.
    if (u && !root()?.contains(b) && b.closest('[role="dialog"]') === u.closest('[role="dialog"]')) {
      if (S.whole) commit();
      else if (S.base && b !== u && b !== rd) flushRefined();
    }
    if (b !== u && b !== rd) return;
    if (b === u ? undoStep() : redoStep()) {
      e.preventDefault();
      e.stopImmediatePropagation();
    } else editorHistoryUsed();
  },
  true,
);

// Verlauf des Editors benutzt: eigenes Wiederholen gilt nicht mehr; Pfeile danach neu einstellen
function editorHistoryUsed() {
  S.redo = [];
  S.redoAfterDiscard = false;
  setTimeout(updateButtons, 0);
}

// Editor geöffnet/geschlossen
let scheduled = false;
new MutationObserver(() => {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    onDomChange();
  });
}).observe(document.body, { childList: true, subtree: true });

function onDomChange() {
  const editor = root();
  syncEyedropper(editor, editor && store());
  bindMaskSliders(editor);
  if (editor) return injectUI();
  stopHistoryWatch?.();
  stopHistoryWatch = null;
  stopToolWatch?.();
  stopToolWatch = null;
  if (S.active || overlay) {
    S.active = false;
    reset();
    document.documentElement.classList.remove("comfyswift-objsel-on");
    removeOverlay();
  }
}

app.registerExtension({ name: "comfyswift.ObjectSelect" });
