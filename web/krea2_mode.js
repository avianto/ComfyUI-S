import { app } from "../../scripts/app.js";

// The mode replaces the final Boolean widget from 0.5.18 in the same position.
// Older workflows end with preview or detail_steps. Never reinterpret those.
const positions = { SDMLX_TiledUpscale: 23, SDMLX_InpaintDetailer: 24 };
const oldKey = "krea2_turbo_fixed_steps";
const key = "krea2_mode";

function migrate(node) {
  const index = positions[node?.type];
  if (!Number.isInteger(index)) return;
  const values = node.widgets_values;
  if (Array.isArray(values) && typeof values[index] === "boolean") {
    values[index] = values[index] ? "Turbo Fixed" : "Standard";
  }
  const input = node.inputs?.find(i => i.name === oldKey);
  if (input) {
    input.name = key;
    if (input.widget) input.widget.name = key;
    if (input.localized_name === oldKey) input.localized_name = key;
    if (input.link == null) input.type = "COMBO";
  }
}

app.registerExtension({
  name: "comfyswift.Krea2Mode",
  beforeConfigureGraph(data) {
    for (const graph of [data, ...(data.definitions?.subgraphs ?? [])]) {
      for (const node of graph.nodes ?? []) migrate(node);
    }
  },
});
