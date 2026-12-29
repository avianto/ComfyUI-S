// ComfyUI-S: 🍏 SDMLX Save Image with preview on. The server sends the live previews of the samplers in front of it
// to this node. The editor keeps showing a node's last preview even after it has new outputs (fine for a sampler),
// so when the image is saved, the previews are dropped and the node shows the saved picture.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { findNode } from "./find_node.js";

const TYPE = "SDMLX_SaveImage";

// Nodes 2.0 draws a node's previews in an extra live-preview picture (with its own size label) at the bottom of the node.
// The save node also has its image gallery, which shows the same preview: both share the height and the size appears
// twice. While previews arrive, the gallery is hidden, so the live picture gets the whole node; after saving, the
// previews are dropped and the gallery shows the saved image again.
// the node's element, only while its graph (or subgraph) is the one on screen
function nodeElement(id) {
  const node = findNode(id);
  if (!node || node.graph !== app.canvas?.graph) return null;
  for (const key of new Set([String(id), String(node.id)])) {
    const el = document.querySelector(`.lg-node[data-node-id="${CSS.escape(key)}"]`);
    if (el) return el;
  }
  return null;
}
function galleryBox(id) {
  const el = nodeElement(id);
  const live = el?.querySelector("img.min-h-55");
  const gallery = el?.querySelector(".image-preview");
  if (!live || !gallery) return null;
  let box = gallery;
  while (box.parentElement && box.parentElement !== live.parentElement) box = box.parentElement;
  return box.parentElement ? box : null;
}
const hidden = new Map(); // node id -> hidden gallery element
function hideGallery(id) {
  const box = galleryBox(id);
  if (!box) return;
  box.style.display = "none";
  hidden.set(String(id), box);
}
function showGallery(id) {
  const box = hidden.get(String(id));
  if (box) box.style.display = "";
  hidden.delete(String(id));
}
function hasLivePicture(id) {
  return !!nodeElement(id)?.querySelector("img.min-h-55");
}

// Vue may draw the gallery anew while previews arrive, so the save nodes that show previews are checked often.
// After saving, the gallery stays hidden until the editor has dropped the live picture (a moment later), so the
// two never show at once.
const live = new Set();
const ending = new Map(); // node id -> checks left
let timer = null;
function tick() {
  for (const id of live) hideGallery(id);
  for (const [id, left] of ending) {
    if (!hasLivePicture(id) || left <= 0) {
      ending.delete(id);
      showGallery(id);
    } else {
      hideGallery(id);
      ending.set(id, left - 1);
    }
  }
  if (!live.size && !ending.size) {
    clearInterval(timer);
    timer = null;
  }
}
function startTicking() {
  setTimeout(tick, 0);
  timer ??= setInterval(tick, 30);
}
function piniaStore(name) {
  const el = document.getElementById("vue-app");
  return el?.__vue_app__?.config?.globalProperties?.$pinia?._s?.get(name);
}
// previews and outputs of a job only paint the workflow tab it was started from
function ownsActiveTab(jobId) {
  const f = piniaStore("execution")?.belongsToActiveWorkflow;
  return typeof f === "function" ? f(jobId) : true;
}

// Save nodes that got previews, per job (the job's tab may be in the background when the image is saved).
const previewNodes = new Map(); // job id -> Set of node ids
// The editor keeps a background tab's previews and puts them back when the tab is shown again; for a save node whose
// image was finished meanwhile they would hide the saved picture. Those nodes are dropped right after the restore.
const finishedInBackground = new Map(); // workflow path -> Set of node ids
function hookPreviewRestore() {
  const store = outputStore();
  if (!store || store.__comfyswiftRestoreHook || typeof store.restorePreviewsForWorkflow !== "function") return !!store?.__comfyswiftRestoreHook;
  const restore = store.restorePreviewsForWorkflow;
  store.restorePreviewsForWorkflow = function (path, ...rest) {
    const r = restore.call(this, path, ...rest);
    const ids = path != null ? finishedInBackground.get(path) : null;
    if (ids) {
      finishedInBackground.delete(path);
      for (const id of ids) {
        // top-level node: its locator id is its own id; nodes in subgraphs are found in the graph just loaded
        if (!id.includes(":") && store.revokePreviewsByLocatorId) store.revokePreviewsByLocatorId(id);
        else store.revokePreviewsByExecutionId?.(id);
      }
      app.graph?.setDirtyCanvas?.(true, true);
    }
    return r;
  };
  store.__comfyswiftRestoreHook = true;
  return true;
}

api.addEventListener("b_preview_with_metadata", ({ detail }) => {
  const id = detail?.displayNodeId ?? detail?.nodeId;
  if (id == null || !ownsActiveTab(detail?.jobId) || findNode(id)?.type !== TYPE) return;
  if (detail?.jobId) {
    if (!previewNodes.has(detail.jobId)) {
      previewNodes.set(detail.jobId, new Set());
      while (previewNodes.size > 50) previewNodes.delete(previewNodes.keys().next().value);
    }
    previewNodes.get(detail.jobId).add(String(id));
  }
  hookPreviewRestore();
  live.add(String(id));
  ending.delete(String(id));
  startTicking();
});
api.addEventListener("execution_interrupted", () => live.clear());
api.addEventListener("execution_error", () => live.clear());

function outputStore() {
  return piniaStore("nodeOutput");
}

api.addEventListener("executed", ({ detail }) => {
  const id = detail?.display_node ?? detail?.node;
  if (id == null) return;
  const jobId = detail?.prompt_id;
  if (jobId && !ownsActiveTab(jobId)) {
    // saved while its tab is in the background: drop the node's previews when that tab is shown again
    if (!previewNodes.get(jobId)?.has(String(id))) return;
    live.delete(String(id));
    const path = piniaStore("execution")?.queuedJobs?.[jobId]?.workflow?.path;
    if (path != null && hookPreviewRestore()) {
      if (!finishedInBackground.has(path)) finishedInBackground.set(path, new Set());
      finishedInBackground.get(path).add(String(id));
    }
    return;
  }
  if (findNode(id)?.type !== TYPE) return;
  const store = outputStore();
  live.delete(String(id));
  ending.set(String(id), 100);  // at most 3 s
  startTicking();
  if (store?.revokePreviewsByExecutionId) store.revokePreviewsByExecutionId(String(id));
  else delete app.nodePreviewImages?.[String(id)];
  app.graph?.setDirtyCanvas?.(true, true);
});

// preview off: the preview_method menu is hidden
function syncPreviewWidgets(node) {
  const v = node.widgets?.find((w) => w.name === "preview")?.value;
  const on = v !== "off" && v !== false;
  let changed = false;
  for (const w of node.widgets ?? []) {
    if (w.name !== "preview_method") continue;
    if (!!w.hidden !== !on) {
      w.hidden = !on;
      changed = true;
    }
  }
  if (!changed) return;
  const min = node.computeSize?.();
  if (min && node.size[1] < min[1]) node.setSize?.([node.size[0], min[1]]);
  node.setDirtyCanvas?.(true, true);
  // Nodes 2.0 draws the widgets from its own copy: tell it they changed
  node.graph?.trigger?.("node:property:changed", { nodeId: node.id, property: "widgets" });
  app.canvas?.setDirty?.(true, true);
}

app.registerExtension({
  name: "comfyswift.SaveImagePreview",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== TYPE) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      const w = this.widgets?.find((x) => x.name === "preview");
      if (w) {
        const cb = w.callback;
        w.callback = (...a) => {
          const res = cb?.apply(w, a);
          syncPreviewWidgets(this);
          return res;
        };
      }
      queueMicrotask(() => syncPreviewWidgets(this));
      return r;
    };
    const configure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const r = configure?.apply(this, arguments);
      // first version of the node: preview on/off, preview_method, preview_area
      const v = info?.widgets_values;
      if (Array.isArray(v) && typeof v[1] === "boolean") {
        const preview = this.widgets?.find((w) => w.name === "preview");
        const method = this.widgets?.find((w) => w.name === "preview_method");
        if (preview) preview.value = v[1] ? (v[3] === "crop" ? "crop" : "full_image") : "off";
        if (method && typeof v[2] === "string") method.value = v[2];
      }
      syncPreviewWidgets(this);
      return r;
    };
  },
});
