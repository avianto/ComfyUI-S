// ComfyUI-S: on the LTX-2 conditioning nodes one click on +/- of "frames" is one second of video.
// LTX needs 8k + 1 frames, so the step is the frame rate rounded to a multiple of 8 (24 fps: 24, 30 fps: 32).
// Typed values stay free on that 8k + 1 grid.
import { app } from "../../scripts/app.js";

const NODES = new Set(["SDMLX_LTX2Conditioning", "SDMLXLTX2KeyframeConditioning"]);

function widget(node, name) {
  return node.widgets?.find((w) => w.name === name);
}

function updateStep(node) {
  const frames = widget(node, "frames");
  const fps = Number(widget(node, "frame_rate")?.value);
  if (!frames || !(fps > 0)) return;
  const step = Math.max(8, Math.round(fps / 8) * 8);
  if (frames.options.step2 === step) return;
  frames.options = { ...frames.options, step2: step, step: step * 10 };
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "comfyswift.LTXFrames",
  nodeCreated(node) {
    if (!NODES.has(node.comfyClass)) return;
    const frames = widget(node, "frames");
    const rate = widget(node, "frame_rate");
    if (!frames || !rate) return;
    // replaces the editor's own rounding, which would pull typed values to whole seconds
    frames.callback = function (value) {
      const { min = 1, max = 1025 } = this.options;
      this.value = Math.min(max, Math.max(min, Math.round((value - 1) / 8) * 8 + 1));
    };
    const original = rate.callback;
    rate.callback = function (...args) {
      const r = original?.apply(this, args);
      updateStep(node);
      return r;
    };
    const onConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
      const r = onConfigure?.apply(this, args);
      updateStep(node);
      return r;
    };
    updateStep(node);
  },
});
