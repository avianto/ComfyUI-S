// ComfyUI-S: keeps the links right when nodes are packed into a subgraph or unpacked again.
import { app } from "../../scripts/app.js";

// 1. Nodes with growing inputs (Ideogram 4.6 Magic Prompt: images.image1, image2 …). The editor copies nodes for a
// subgraph. A fresh copy starts with its first image input only, and the editor appends the others at the end, so the
// copy's inputs are in another order than the original's, while the links still carry the old input numbers: the prompt
// text ended up on max_length, an image on prompt. So the missing inputs are added where they belong (behind the
// group's last one) before the saved node is applied to the copy.
function growInputs(node, data) {
  const groups = node.comfyDynamic?.autogrow;
  if (!groups || !Array.isArray(data?.inputs) || !Array.isArray(node.inputs)) return;
  const groupOf = (name) => Object.keys(groups).find((g) => name?.startsWith(`${g}.`));
  for (const saved of data.inputs) {
    const group = groupOf(saved?.name);
    if (!group || node.inputs.some((i) => i.name === saved.name)) continue;
    const last = node.inputs.findLastIndex((i) => groupOf(i.name) === group);
    // groups of input fields (not only sockets) also need their widgets: left to the editor
    if (last < 0 || node.inputs[last].widget || saved.widget) continue;
    const { type, shape } = node.inputs[last];
    node.addInput(saved.name, type, { shape, label: saved.label, localized_name: saved.localized_name });
    node.inputs.splice(last + 1, 0, node.inputs.pop());
  }
}

// 2. Workflows from the SDMLX Suite carry its old type names (MLX_MODEL, mlx_clip …) and, for some nodes, the old input
// name mlx_model. The app uses ComfyUI's types, and the editor refuses a new connection between an old and a new name,
// which it has to make when it packs or unpacks. So old names are replaced while a workflow is loaded.
const TYPES = { sdmlx_model: "MODEL", mlx_model: "MODEL", mlx_clip: "CLIP", mlx_vae: "VAE", mlx_conditioning: "CONDITIONING",
  mlx_latent: "LATENT", mlx_controlnet: "CONTROL_NET" };

function newType(type) {
  if (typeof type !== "string") return type;
  return [...new Set(type.split(",").map((t) => TYPES[t.toLowerCase()] ?? t))].join(",");
}

function renameTypes(slots) {
  for (const s of slots ?? []) if (s && newType(s.type) !== s.type) s.type = newType(s.type);
}

function renameModelInput(node, links) {
  const required = window.LiteGraph?.registered_node_types?.[node.type]?.nodeData?.input?.required;
  if (!required?.sdmlx_model || required.mlx_model || !Array.isArray(node.inputs)) return;
  const old = node.inputs.findIndex((i) => i?.name === "mlx_model");
  if (old < 0) return;
  const now = node.inputs.findIndex((i) => i?.name === "sdmlx_model");
  if (now < 0) {
    node.inputs[old].name = "sdmlx_model";
    return;
  }
  // both are there (saved again by this app): the link moves over, the old input goes if it is the last one
  if (node.inputs[old].link != null && node.inputs[now].link == null) {
    for (const l of links ?? []) {
      if (Array.isArray(l)) {
        if (String(l[3]) === String(node.id) && l[4] === old) l[4] = now;
      } else if (l && String(l.target_id) === String(node.id) && l.target_slot === old) l.target_slot = now;
    }
    node.inputs[now].link = node.inputs[old].link;
    node.inputs[old].link = null;
  }
  if (node.inputs[old].link == null && old === node.inputs.length - 1) node.inputs.pop();
}

function convertGraph(graph) {
  for (const n of graph?.nodes ?? []) {
    renameTypes(n?.inputs);
    renameTypes(n?.outputs);
    renameModelInput(n, graph.links);
    // Saved workflows can restore their own socket list over the sampler definition.
    // Append only to the original three slots so all existing link indices stay valid.
    if (n?.type === "SDMLXLTX2Sampler" && n.outputs?.length === 3 &&
        n.outputs.every((slot, i) => slot?.name === ["frames", "audio", "latent"][i])) {
      n.outputs.push({ name: "last_frame", type: "IMAGE", links: [] });
    }
    // Migrate legacy combo values in place, including nested workflows.
    const values = n?.widgets_values;
    if (n?.type === "SDMLXLTX2Sampler" && Array.isArray(values)) {
      n.widgets_values = values.map(v => v === "genau" ? "precise" : v === "schnell" ? "fast" : v);
    } else if (n?.type === "SDMLX_MaskCrop" && values?.[0] === "nur Maske") {
      values[0] = "mask only";
    }
  }
  for (const l of graph?.links ?? []) {
    if (Array.isArray(l)) l[5] = newType(l[5]);
    else if (l) l.type = newType(l.type);
  }
  // a subgraph's own inputs and outputs
  renameTypes(graph?.inputs);
  renameTypes(graph?.outputs);
}

app.registerExtension({
  name: "comfyswift.subgraphLinks",
  beforeRegisterNodeDef(nodeType, nodeData) {
    const specs = [nodeData?.input?.required, nodeData?.input?.optional].flatMap((g) => Object.values(g ?? {}));
    if (!specs.some((s) => s?.[0] === "COMFY_AUTOGROW_V3")) return;
    const configure = nodeType.prototype.configure;
    nodeType.prototype.configure = function (data, ...rest) {
      try { growInputs(this, data); } catch (e) { console.warn("ComfyUI-S growing inputs:", e); }
      return configure.call(this, data, ...rest);
    };
  },
  beforeConfigureGraph(data) {
    try {
      convertGraph(data);
      for (const sg of data?.definitions?.subgraphs ?? []) convertGraph(sg);
    } catch (e) {
      console.warn("ComfyUI-S type names:", e);
    }
  },
});
