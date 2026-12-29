// ComfyUI-S: with Nodes 2.0 a click brings a node to the front only on screen (a z-index in the layout store);
// the saved workflow keeps the creation order. After switching tabs or reopening the workflow that order returns and a
// node tucked away behind another one pops up in front. When the visible graph is serialized, list its nodes in their
// on-screen stacking order (back to front), so loading stacks them the same way again.
import { app } from "../../scripts/app.js";

function stacking() {
  const z = new Map();
  for (const el of document.querySelectorAll(".lg-node[data-node-id]")) {
    if (el.closest('[data-ghost="true"]')) continue;
    const id = el.getAttribute("data-node-id").replace(/^(.*:)+/, "");
    const v = parseInt(getComputedStyle(el).zIndex, 10);
    if (Number.isFinite(v)) z.set(id, v);
  }
  return z;
}

app.registerExtension({
  name: "comfyswift.nodeOrder",
  setup() {
    const proto = Object.getPrototypeOf(app.graph);
    const serialize = proto?.serialize;
    if (typeof serialize !== "function" || proto.__comfyswiftNodeOrder) return;
    proto.__comfyswiftNodeOrder = true;
    proto.serialize = function (...args) {
      const data = serialize.apply(this, args);
      try {
        if (this === app.canvas?.graph && Array.isArray(data?.nodes) && data.nodes.length > 1) {
          const z = stacking();
          if (z.size) {
            const rank = (n) => z.get(String(n.id)) ?? -Infinity;
            const sorted = data.nodes.map((n, i) => [n, i]).sort((a, b) => rank(a[0]) - rank(b[0]) || a[1] - b[1]).map((x) => x[0]);
            data.nodes = sorted;
          }
        }
      } catch (e) {
        console.warn("ComfyUI-S node order:", e);
      }
      return data;
    };
  },
});
