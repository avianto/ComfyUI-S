// ComfyUI-S: 🍏 SDMLX Live Preview. A node that only lives in the editor (it is not sent to the server) and shows
// the live preview of whichever node is sampling right now, as large as the node is. The sampler can stay small.
// Previews come only from samplers that send them (SDMLX KSampler: preview on). The sampler then shows none itself.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { findNode } from "./find_node.js";

const TYPE = "SDMLX_LivePreview";
const nodes = new Set();
let source = null; // node id of the last preview
let step = "";

function caption() {
  const n = findNode(source);
  const name = n ? n.title || n.type : source != null ? `#${source}` : "";
  return [name, step].filter(Boolean).join(" · ");
}

function show(blob) {
  for (const node of nodes) node.sdmlxShow?.(blob);
}

// The editor draws previews into the sampler from "b_preview_with_metadata". While a Live Preview node is in the open
// workflow, that event is held back, so the preview shows only here and the sampler can stay small.
const dispatch = api.dispatchCustomEvent.bind(api);
api.dispatchCustomEvent = function (type, detail) {
  if (type === "b_preview_with_metadata") {
    const id = detail?.displayNodeId ?? detail?.nodeId ?? null;
    // previews for a 🍏 SDMLX Save Image with preview on always reach it (the server sends them there as well)
    if (findNode(id)?.type === "SDMLX_SaveImage") return dispatch(type, detail);
    source = id;
    if ([...nodes].some((n) => n.graph)) return true;
  }
  return dispatch(type, detail);
};
api.addEventListener("b_preview", (e) => show(e.detail));
api.addEventListener("progress", (e) => {
  const d = e.detail;
  if (d?.max > 1) step = `Step ${d.value}/${d.max}`;
  for (const node of nodes) node.sdmlxCaption?.();
});
api.addEventListener("execution_start", () => {
  step = "";
});

app.registerExtension({
  name: "comfyswift.LivePreview",
  registerCustomNodes() {
    const { LGraphNode, LiteGraph } = window;
    class LivePreview extends LGraphNode {
      constructor(title) {
        super(title);
        this.isVirtualNode = true;
        this.serialize_widgets = false;

        const wrap = document.createElement("div");
        wrap.style.cssText =
          "position:relative;width:100%;height:100%;min-height:200px;display:flex;align-items:center;" +
          "justify-content:center;background:#111;border-radius:6px;overflow:hidden;";
        const img = document.createElement("img");
        // previews come at latent size (1024 px image: 128 px), so stretch them to the node
        img.style.cssText = "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:none;";
        const text = document.createElement("div");
        text.style.cssText =
          "position:absolute;left:8px;bottom:6px;font:12px sans-serif;color:#ddd;text-shadow:0 0 3px #000;";
        text.textContent = "Waiting for a preview. Enable previews on the sampler.";
        wrap.append(img, text);

        let url = null;
        img.onload = () => {
          if (img.dataset.old) URL.revokeObjectURL(img.dataset.old);
          delete img.dataset.old;
        };
        this.sdmlxShow = (blob) => {
          if (url) img.dataset.old = url;
          url = URL.createObjectURL(blob);
          img.src = url;
          img.style.display = "block";
          text.textContent = caption();
        };
        this.sdmlxCaption = () => {
          if (img.style.display === "block") text.textContent = caption();
        };

        const w = this.addDOMWidget("live_preview", "sdmlx_live_preview", wrap, {
          serialize: false,
          hideOnZoom: false,
          getMinHeight: () => 200,
        });
        w.serialize = false;
        this.size = [512, 560];
      }
      onAdded() {
        nodes.add(this);
      }
      onRemoved() {
        nodes.delete(this);
      }
    }
    LiteGraph.registerNodeType(TYPE, Object.assign(LivePreview, { title: "🍏 SDMLX Live Preview" }));
    LivePreview.category = "SDMLX/Image";
  },
});
