// ComfyUI-S: on the SDMLX Inpaint Detailer, guide_size, guide_size_for, max_size, grow_mask and soft_mask have no effect while
// an SDMLX MOSS Inpaint node is connected to model_inpaint_patch (its megapixels set the size, its mask_blur the soft
// edge). Grey them out then.
import { app } from "../../scripts/app.js";

const SIZE_WIDGETS = ["guide_size", "guide_size_for", "max_size", "grow_mask", "soft_mask"];

function mossConnected(node) {
  const input = node.inputs?.find((i) => i.name === "qwen_setup");
  if (input?.link == null) return false;
  const graph = node.graph ?? app.graph;
  const link = graph.links?.get ? graph.links.get(input.link) : graph.links?.[input.link];
  const origin = link && graph.getNodeById(link.origin_id);
  return origin?.comfyClass === "SDMLXMossInpaint";
}

function update(node) {
  const off = mossConnected(node);
  let changed = false;
  for (const w of node.widgets ?? []) {
    if (!SIZE_WIDGETS.includes(w.name) || !!w.options?.disabled === off) continue;
    w.disabled = off;  // classic canvas
    w.options = { ...w.options, disabled: off };  // Nodes 2.0
    changed = true;
  }
  if (changed) node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "comfyswift.DetailerMoss",
  nodeCreated(node) {
    if (node.comfyClass !== "SDMLX_InpaintDetailer") return;
    for (const hook of ["onConnectionsChange", "onConfigure"]) {
      const original = node[hook];
      node[hook] = function (...args) {
        const r = original?.apply(this, args);
        // the link is complete only after this call returns
        queueMicrotask(() => update(node));
        return r;
      };
    }
    queueMicrotask(() => update(node));
  },
  afterConfigureGraph() {
    for (const node of app.graph?._nodes ?? []) if (node.comfyClass === "SDMLX_InpaintDetailer") update(node);
  },
});
