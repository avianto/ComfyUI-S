// ComfyUI-S: the SDMLX Inpaint Detailer's widgets are grouped (size, mask, sampling; layout 2, edge_shift added in layout 3) and soft_mask now uses
// the MOSS patch's unit (blur sigma; the old value was the blur radius, three times as large). Workflows store widget
// values by position, so workflows saved before (Suite, templates, older Swift versions) are converted while loading.
import { app } from "../../scripts/app.js";

const TYPE = "SDMLX_InpaintDetailer";
const MARK = "comfyswift.detailerLayout";
const OLD = ["crop", "guide_size", "guide_size_for", "max_size", "resize_method", "soft_mask", "soft_mask_strength", "crop_blend",
  "denoise", "seed", "control_after_generate", "steps", "cfg", "sampler_name", "scheduler", "force_no_cfg", "speed_patch",
  "patch_strength", "spectrum_acceleration", "max_megapixels", "preview", "megapixels", "grow_mask"];
const L2 = ["crop", "megapixels", "guide_size", "guide_size_for", "max_size", "max_megapixels", "resize_method", "grow_mask",
  "soft_mask", "soft_mask_strength", "crop_blend", "denoise", "seed", "control_after_generate", "steps", "cfg", "sampler_name",
  "scheduler", "force_no_cfg", "speed_patch", "patch_strength", "spectrum_acceleration", "preview"];
// layout 3: edge_shift after soft_mask
const NEW = [...L2.slice(0, 9), "edge_shift", ...L2.slice(9)];
const DEFAULTS = { megapixels: 0, grow_mask: 8, edge_shift: 0, max_megapixels: 4.5, preview: false };

function convert(node) {
  const layout = node?.properties?.[MARK] ?? 1;
  if (node?.type !== TYPE || layout >= 3 || !Array.isArray(node.widgets_values)) return;
  const old = {};
  (layout === 2 ? L2 : OLD).forEach((name, i) => { if (i < node.widgets_values.length) old[name] = node.widgets_values[i]; });
  // layout 1 stored soft_mask as the blur radius (three times the sigma)
  if (layout === 1 && typeof old.soft_mask === "number") old.soft_mask = Math.round(old.soft_mask / 3);
  node.widgets_values = NEW.map((name) => (name in old ? old[name] : DEFAULTS[name]));
  node.properties = { ...(node.properties ?? {}), [MARK]: 3 };
}

function convertGraph(data) {
  for (const n of data?.nodes ?? []) convert(n);
  for (const sg of data?.definitions?.subgraphs ?? []) for (const n of sg.nodes ?? []) convert(n);
}

app.registerExtension({
  name: "comfyswift.DetailerLayout",
  beforeConfigureGraph(data) {
    try { convertGraph(data); } catch (e) { console.warn("ComfyUI-S detailer layout:", e); }
  },
  nodeCreated(node) {
    // new nodes are created in the new layout
    if (node.comfyClass === TYPE) node.properties = { ...(node.properties ?? {}), [MARK]: 3 };
  },
});
