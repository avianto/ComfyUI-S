// ComfyUI-S: a template knows which models it needs (workflow extra.comfyui_s, written by Tools/sdmlx-templates/build.py).
// When it is opened and something is missing, a card offers the download into the models folder; the server does the
// loading (Sources/ComfySwiftServer/ModelDownloads.swift), so it goes on when the card is closed. Models that are there but
// in another subfolder are selected in the loaders by themselves.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const gb = n => n >= 1e8 ? (n / 1e9).toFixed(1) + " GB" : Math.max(1, Math.round(n / 1e6)) + " MB";
const base = p => String(p).split("/").pop();
let card = null, timer = null, need = null;
// Scoped to this open workflow. Never serialize dismissals into shared templates.
const dismissed = new Set();

async function status(ids) {
  let selection = "";
  if (ids.includes("moss_dmd8")) {
    const loader = [...allNodes(app.graph?.rootGraph ?? app.graph)].find(n => (n.comfyClass ?? n.type) === "SDMLX_CheckpointLoader");
    const value = loader?.widgets?.find(w => w.name === "ckpt_name")?.value;
    if (typeof value === "string") selection = "&moss=" + encodeURIComponent(value);
  }
  const r = await api.fetchApi("/comfyswift/models?ids=" + ids.join(",") + selection);
  return r.ok ? r.json() : null;
}
async function post(path, ids) {
  const r = await api.fetchApi("/comfyswift/models/" + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ids }) });
  const j = await r.json().catch(() => ({}));
  return r.ok ? null : j.error || "Error " + r.status;
}

function* allNodes(graph) {
  for (const n of graph?.nodes ?? graph?._nodes ?? []) { yield n; if (n.subgraph) yield* allNodes(n.subgraph); }
}
// Only replace catalog defaults in model widgets. Notes, prompts and custom selections stay untouched.
const modelWidgets = new Set(["ckpt_name", "unet_name", "text_encoder_name", "clip_name", "vae_name", "lora_name", "faceid_lora", "control_net_name", "ipadapter_name", "clip_vision_name"]);
// Use the server's loader-specific file lists, not widget.options.values. Several
// combo widgets append the missing saved value to their own options on import.
const otherModelWidgets = new Set(["package_name", "model_name", "upscale_model_name", "identity_projector"]);
let ambiguous = new WeakSet();
let importVersion = 0;
async function restoreModelPaths(graph, version) {
  const targets = [];
  for (const n of allNodes(graph)) {
    const node = n.comfyClass ?? n.type;
    for (const w of n.widgets ?? []) {
      const field = w.name;
      if (!modelWidgets.has(field) && !otherModelWidgets.has(field) && !/^lora_\d+$/.test(field)
        && !(node === "ModelPatchLoader" && field === "name")) continue;
      if (typeof w.value !== "string" || !w.value || w.value === "None") continue;
      if (n.inputs?.some(i => i.link != null && (i.widget?.name ?? i.name) === field)) continue;
      targets.push({ n, w, selection: { node, field, value: w.value } });
    }
  }
  if (!targets.length) return;
  const response = await api.fetchApi("/comfyswift/models/resolve", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(targets.map(t => t.selection)),
  });
  if (!response.ok) return;
  const changes = await response.json();
  if (version !== importVersion || (app.graph?.rootGraph ?? app.graph) !== graph) return;
  const conflicts = new Set();
  for (const { index, path, ambiguous: multiple } of changes) {
    const { n, w, selection } = targets[index];
    if (w.value !== selection.value) continue;
    if (multiple) {
      ambiguous.add(w);
      conflicts.add(base(w.value.replaceAll("\\", "/")));
      continue;
    }
    // Moving a file does not change the checkpoint's saved Raw/Dev override.
    if (w.sdmlxAutoSourceBinding) w.sdmlxAutoSourceBinding.selected = path;
    w.value = path;
    w.callback?.(path, app.canvas, n);
    n.setDirtyCanvas?.(true, true);
  }
  if (conflicts.size) app.extensionManager?.toast?.add?.({
    severity: "warn", summary: "Multiple matching models",
    detail: "Choose the correct folder for " + [...conflicts].join(", "), life: 9000,
  });
}
function selectInstalled(items) {
  const at = new Map(items.filter(i => i.installed && i.file && i.rel).map(i => [i.file, i]));
  let changed = false;
  for (const n of allNodes(app.graph?.rootGraph ?? app.graph)) for (const w of n.widgets ?? []) {
    if (ambiguous.has(w) || !modelWidgets.has(w.name) || typeof w.value !== "string") continue;
    const i = at.get(base(w.value));
    if (!i) continue;
    const original = i.folder ? i.dir.replace(/^SDMLX\//, "sdmlx/") : i.dir + "/" + i.file;
    if (w.value !== i.file && w.value !== original && w.value !== original.replace(/^[^/]+\//, "")) continue;
    const want = i.selection ?? ((w.value.startsWith("diffusion_models/") ? "diffusion_models/" : "") + i.rel);
    if (w.value !== want) { w.value = want; w.callback?.(want, app.canvas, n); changed = true; }
  }
  if (changed) app.graph.setDirtyCanvas(true, true);
}
/// SDXL templates leave the checkpoint open: take the first one there is
function selectCheckpoint(selection) {
  for (const n of allNodes(app.graph?.rootGraph ?? app.graph)) {
    if (n.type !== "SDMLX_CheckpointLoader" && n.type !== "SDMLX_Loader") continue;
    const w = n.widgets?.[0];
    if (w && !w.value && selection) { w.value = selection; w.callback?.(w.value, app.canvas, n); }
  }
}

function el(tag, style, text) { const e = document.createElement(tag); if (style) e.style.cssText = style; if (text != null) e.textContent = text; return e; }
function button(text, primary, action) {
  const b = el("button", `border:0;border-radius:6px;padding:6px 12px;cursor:pointer;font:inherit;white-space:nowrap;` +
    (primary ? "background:#2f6fed;color:#fff" : "background:var(--comfy-input-bg,#333);color:var(--input-text,#ddd)"), text);
  b.onclick = action;
  return b;
}
function link(text, url) { const a = el("a", "color:#6ea0ff", text); a.href = url; a.target = "_blank"; a.rel = "noopener"; return a; }
function close() { card?.remove(); card = null; clearTimeout(timer); }

function render(data, problem) {
  const missing = data.items.filter(i => !i.installed && !dismissed.has(i.id));
  if (!missing.length) return close();
  function dismiss(items) {
    for (const i of items) dismissed.add(i.id);
    render(data, problem);
  }
  card ??= document.body.appendChild(el("div", "position:fixed;right:16px;top:64px;width:430px;max-height:75vh;overflow:auto;z-index:1500;" +
    "padding:16px;border-radius:12px;font:13px/1.45 system-ui;box-shadow:0 8px 30px #0008;" +
    "background:var(--comfy-menu-bg,#222);color:var(--input-text,#ddd);border:1px solid var(--border-color,#444)"));
  card.dataset.testid = "comfyui-s-models";
  card.replaceChildren();
  const choose = need.any && !data.sdxl;
  const either = i => choose && need.any.includes(i.id);  // one of these is enough
  missing.sort((a, b) => either(a) - either(b));
  const others = missing.filter(i => !either(i));
  card.append(el("div", "font-weight:600;font-size:15px;margin-bottom:4px", choose && !others.length ? "This template needs an SDXL model" : "This template needs additional models"));
  card.append(el("div", "opacity:.75;margin-bottom:10px", (choose && !others.length ? "Choose one. " : "") + `Downloads go to ${data.root} (${gb(data.free)} free). By downloading a model, you accept its license.`));
  let titled = !others.length;
  for (const i of missing) {
    if (either(i) && !titled) {
      titled = true;
      card.append(el("div", "font-weight:600;margin:12px 0 4px", "Also choose one SDXL model"));
    }
    const row = el("div", "padding:8px 0;border-top:1px solid var(--border-color,#444)");
    const head = el("div", "display:flex;gap:8px;align-items:center");
    const name = el("div", "flex:1;min-width:0");
    name.append(el("div", "font-weight:500", i.title));
    const sub = el("div", "opacity:.75;font-size:12px", gb(i.size) + " · License: ");
    sub.append(link(i.license, i.page));
    name.append(sub);
    head.append(name);
    const busy = ["queued", "running", "checking"].includes(i.state);
    if (missing.length > 1 && !busy) head.append(button("Dismiss", false, () => dismiss([i])));
    if (i.gated) head.append(button("Open Page", false, () => window.open(i.page, "_blank")));
    else if (busy) head.append(button("Cancel", false, async () => { await post("cancel", [i.id]); update(); }));
    else head.append(button(i.received > 0 ? "Resume" : "Download", true, () => begin([i.id])));
    row.append(head);
    if (i.gated) row.append(el("div", "font-size:12px;margin-top:4px;opacity:.85",
      `Sign in to Hugging Face with a free account, accept the license, download ${i.file} and put it in ${i.dir}.`));
    if (busy || i.received > 0) {
      const bar = el("div", "height:5px;border-radius:3px;background:#8884;margin-top:6px;overflow:hidden");
      bar.append(el("div", `height:100%;background:#2f6fed;width:${Math.min(100, 100 * i.received / i.size)}%`));
      row.append(bar, el("div", "font-size:12px;opacity:.75;margin-top:2px",
        i.state === "queued" ? "Queued" : i.state === "checking" ? "Checking…" : `${gb(i.received)} of ${gb(i.size)}`));
    }
    if (i.hint) row.append(el("div", "color:#ffcc66;font-size:12px;margin-top:4px", i.hint));
    if (i.error) row.append(el("div", "color:#ff8a80;font-size:12px;margin-top:4px", i.error));
    card.append(row);
  }
  if (problem) card.append(el("div", "color:#ff8a80;margin:8px 0", problem));
  const foot = el("div", "display:flex;gap:8px;justify-content:flex-end;margin-top:10px");
  const open = others.filter(i => !i.gated && !["queued", "running", "checking"].includes(i.state));
  foot.append(button(missing.length > 1 ? "Dismiss All" : "Dismiss", false, () => dismiss(missing)));
  if (open.length > 1) foot.append(button(`Download All (${gb(open.reduce((s, i) => s + i.size - i.received, 0))})`, true, () => begin(open.map(i => i.id))));
  card.append(foot);
}

async function begin(ids) {
  const problem = await post("download", ids);
  update(problem);
}

async function update(problem) {
  clearTimeout(timer);
  const want = need;
  if (!want) return close();
  const data = await status([...(want.models ?? []), ...(want.any ?? [])]).catch(() => null);
  if (!data || want !== need) return;
  if (want.any && data.sdxl) data.items = data.items.filter(i => !want.any.includes(i.id) || ["queued", "running", "checking"].includes(i.state));
  if (want.any) selectCheckpoint(data.sdxlSelection);
  const wasOpen = !!card;
  selectInstalled(data.items);
  if (data.items.every(i => i.installed || dismissed.has(i.id))) {
    close();
    if (wasOpen) {  // just finished: the loaders' menus learn the new files
      await app.refreshComboInNodes?.();
      if (want !== need) return;
      selectInstalled(data.items);
      if (want.any) selectCheckpoint(data.sdxlSelection);
      // Recheck the resolved paths, not the pre-download warning list.
      await app.refreshMissingModels?.({ reloadDefs: false, silent: true });
      if (want !== need) return;
      if (data.items.every(i => i.installed)) {
        app.extensionManager?.toast?.add?.({ severity: "success", summary: "Models downloaded", detail: "The template is ready to run.", life: 6000 });
      }
    }
    return;
  }
  render(data, typeof problem === "string" ? problem : null);
  if (!card) return;
  const busy = data.items.some(i => ["queued", "running", "checking"].includes(i.state));
  timer = setTimeout(update, busy ? 1000 : 5000);  // also notices files that were put into the folder by hand
}

app.registerExtension({
  name: "ComfySwift.ModelDownloads",
  async afterConfigureGraph() {
    const graph = app.graph?.rootGraph ?? app.graph;
    const version = ++importVersion;
    ambiguous = new WeakSet();
    need = graph?.extra?.comfyui_s ?? null;
    close();
    dismissed.clear();
    // The editor scans for missing models immediately after this hook. Resolve
    // subfolder paths first so it never reports the obsolete template defaults.
    try { await restoreModelPaths(graph, version); }
    catch (error) { console.warn("Could not check saved model paths", error); }
    if (version === importVersion && need) await update();
  },
});
