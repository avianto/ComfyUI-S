import { app } from "../../scripts/app.js";

const hires = "SDMLX_HiresFix";
const obsolete = new Set(["speed_patch_input", "spectrum_acceleration_advanced",
  "spectrum_acceleration", "krea2_mode", "krea2_turbo_fixed_steps"]);

// Up to 0.5.19 Spectrum occupied widget 15, with decode_mode immediately after it.
// Editing the saved input list also requires updating the graph's target slots.
function migrate(graph, node) {
  if (node.type !== hires) return;
  const values = node.widgets_values;
  const inputs = node.inputs ?? [];
  const oldLayout = Array.isArray(values) && ["auto", "full", "tiled"].includes(values[16]);
  if (!oldLayout && !inputs.some(i => obsolete.has(i.name))
      && !Object.keys(values ?? {}).some(key => obsolete.has(key))) return;

  if (Array.isArray(values)) {
    if (oldLayout) values.splice(15, 1);
    // The retired schedule selector followed the four mask controls.
    values.splice(23, 1);
  } else if (values) {
    for (const key of obsolete) delete values[key];
  }
  node.inputs = inputs.filter(i => !obsolete.has(i.name));
  if (node.size) node.size[1] = 0;
  if (!graph.links) return;
  graph.links = graph.links.filter(link => {
    const array = Array.isArray(link);
    if (String(array ? link[3] : link.target_id) !== String(node.id)) return true;
    const input = inputs[array ? link[4] : link.target_slot];
    if (!input) return true;
    const slot = node.inputs.indexOf(input);
    if (slot < 0) {
      const source = graph.nodes.find(n => String(n.id) === String(array ? link[1] : link.origin_id));
      const output = source?.outputs?.[array ? link[2] : link.origin_slot];
      if (output?.links) output.links = output.links.filter(id => id !== (array ? link[0] : link.id));
      return false;
    }
    if (array) link[4] = slot;
    else link.target_slot = slot;
    return true;
  });
}

const originalLabels = new WeakMap();
function refresh(node) {
  const widgets = Object.fromEntries((node.widgets ?? []).map(w => [w.name, w]));
  const linked = key => node.inputs?.some(i => i.name === key && i.link != null);
  const custom = widgets.custom_size?.value || linked("custom_size");
  const patch = widgets.speed_patch?.value !== "None" || linked("speed_patch");
  const tiled = widgets.decode_mode?.value === "tiled" || linked("decode_mode");
  const mask = linked("denoise_mask");
  const conditional = {
    scale_factor: !custom || linked("custom_size"), custom_width: custom, custom_height: custom,
    patch_strength: patch, decode_tile_size: tiled, decode_overlap: tiled,
    denoise_min: mask, detail_steps: mask, mask_blur: mask, invert_mask: mask,
  };
  const advanced = {
    custom_size: !custom, resize_method: widgets.resize_method?.value === "lanczos",
    force_no_cfg: !widgets.force_no_cfg?.value, speed_patch: !patch, decode_mode: widgets.decode_mode?.value === "auto",
  };
  // Disabled widgets hide their value on the canvas. Show the effective
  // setting in their label without changing the saved sampling preferences.
  const zoo = linked("sampler_zoo");
  const overrides = {
    sampler_name: zoo ? "Sampler Zoo" : null,
    scheduler: zoo ? "Sampler Zoo" : null,
    cfg: widgets.force_no_cfg?.value ? "1" : null,
  };
  for (const [name, w] of Object.entries(widgets)) {
    if (name in conditional) w.hidden = !conditional[name] && !linked(name);
    if (name in advanced) w.advanced = advanced[name] && !linked(name);
    if (name in overrides) {
      const effective = overrides[name];
      w.disabled = effective != null;
      if (effective != null) {
        if (!originalLabels.has(w)) originalLabels.set(w, w.label);
        w.label = name + " (" + effective + ")";
      } else if (originalLabels.has(w)) {
        w.label = originalLabels.get(w);
        originalLabels.delete(w);
      }
    }
  }
  const height = node.computeSize()[1];
  if (height !== node.size[1]) node.setSize([node.size[0], height]);
  node.setDirtyCanvas?.(true, true);
}

function after(target, key, callback) {
  const original = target[key];
  target[key] = function (...args) {
    const result = original?.apply(this, args);
    callback();
    return result;
  };
}

app.registerExtension({
  name: "comfyswift.HiresFix",
  beforeConfigureGraph(data) {
    for (const graph of [data, ...(data.definitions?.subgraphs ?? [])]) {
      for (const node of graph.nodes ?? []) migrate(graph, node);
    }
  },
  nodeCreated(node) {
    if ((node.comfyClass ?? node.type) !== hires) return;
    // This frontend reserves canvas rows even for collapsed Advanced controls.
    // Use its own row visibility rule for layout, leaving serialization intact.
    const layout = node.getLayoutWidgets;
    if (layout) node.getLayoutWidgets = function () {
      const rows = layout.call(this);
      return this.collapsed ? rows : rows.filter(w => this.isWidgetRowVisible(w));
    };
    let pending = false;
    const schedule = () => {
      if (pending) return;
      pending = true;
      queueMicrotask(() => {
        pending = false;
        refresh(node);
      });
    };
    for (const key of ["onConfigure", "onGraphConfigured", "onConnectionsChange", "onWidgetChanged", "toggleAdvanced"]) {
      after(node, key, schedule);
    }
    for (const w of node.widgets) {
      if (["custom_size", "speed_patch", "decode_mode", "resize_method", "force_no_cfg"].includes(w.name)) {
        after(w, "callback", schedule);
      }
    }
    schedule();
  },
});
