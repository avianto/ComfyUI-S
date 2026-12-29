// ComfyUI-S: Video Helper Suite workflows save their widget values as an object keyed by widget name
// (the VHS editor extension does that). Without that extension the standard editor expects a list, so the values
// would be lost. This restores them by name.
import { app } from "../../scripts/app.js";

app.registerExtension({
  name: "comfyswift.vhsCompat",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!nodeData?.name?.startsWith("VHS_")) return;
    const configure = nodeType.prototype.configure;
    nodeType.prototype.configure = function (info) {
      const values = info?.widgets_values;
      const byName = values && !Array.isArray(values) && typeof values === "object" ? values : null;
      if (byName) info = { ...info, widgets_values: [] };
      const r = configure?.apply(this, [info]);
      if (byName) {
        for (const w of this.widgets ?? []) {
          if (w.name in byName && byName[w.name] !== undefined && typeof byName[w.name] !== "object") w.value = byName[w.name];
        }
      }
      return r;
    };
  },
});
