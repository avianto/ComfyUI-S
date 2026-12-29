// ComfyUI-S: speed patch presets on every SDMLX sampler node (KSampler, Inpaint Detailer, Hires Fix, Tiled Upscale).
// Choosing a speed patch sets the patch's recommended settings (steps, CFG, sampler, scheduler, ...) as a starting
// point; nothing is locked, every field stays editable. The settings from before are remembered: choosing "None"
// brings them back, and switching between two patches starts from them again, so no value of the first patch is left
// behind. The presets come from the server (speed_patch option "comfyswiftPresets"); the SDMLX Suite's own preset
// script is switched off in the app (Tools/patch-sdmlx-web.py), so only this one runs.
import { app } from "../../scripts/app.js";

const SNAPSHOT_KEY = "comfyswift_before_speed_patch";

function widget(node, name) {
  return node.widgets?.find((w) => w.name === name);
}

function applyPreset(node, presets, selection) {
  node.properties = node.properties || {};
  const saved = node.properties[SNAPSHOT_KEY];
  const preset = presets[selection];

  if (saved) {
    // Start from the settings before the first patch (also when switching patch -> patch).
    for (const [name, value] of Object.entries(saved)) {
      const w = widget(node, name);
      if (w && value !== undefined) w.value = value;
    }
    if (!preset) delete node.properties[SNAPSHOT_KEY];
  }
  if (preset) {
    if (!saved) {
      // Remember every field any preset may touch, so later switches restore all of them.
      const names = new Set(Object.values(presets).flatMap((p) => Object.keys(p)));
      node.properties[SNAPSHOT_KEY] = Object.fromEntries([...names].map((n) => [n, widget(node, n)?.value]));
    }
    for (const [name, value] of Object.entries(preset)) {
      const w = widget(node, name);
      // only values the field offers (e.g. a scheduler a node does not have stays as it is)
      const choices = w?.options?.values;
      if (w && (!Array.isArray(choices) || choices.includes(value))) w.value = value;
    }
  }
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "comfyswift.SpeedPatchPresets",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    const presets = nodeData.input?.required?.speed_patch?.[1]?.comfyswiftPresets;
    if (!presets || !Object.keys(presets).length) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);
      const node = this;
      // Hook only user selections; loading a saved workflow never rewrites its values.
      setTimeout(() => {
        const w = widget(node, "speed_patch");
        if (!w || w.comfyswiftHooked) return;
        const original = w.callback;
        w.callback = function (value, ...args) {
          const r = original?.call(this, value, ...args);
          applyPreset(node, presets, value);
          return r;
        };
        w.comfyswiftHooked = true;
        w.tooltip = "Speed Patch sets recommended defaults for steps, CFG, sampler and scheduler. You can adjust them. "
          + "Qwen 2.1 patches use their own sigma curve at the recommended step count. At other step counts they act as regular LoRAs. "
          + "Select None to restore the previous settings.";
      }, 0);
      return result;
    };
  },
});
