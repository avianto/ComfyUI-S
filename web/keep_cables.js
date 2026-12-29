// ComfyUI-S: an input does not lose its cable by accident.
//
// The editor picks up an input's cable as soon as the pointer is pressed on the input and moved a little. Letting go
// over the empty canvas then unplugs it without a word, and with hidden links nobody sees it (a prompt that never
// reaches the model). So: letting go close to where the pointer was pressed leaves the cable where it was. Dragging it
// further away still unplugs it, and a short message names the input.
//
// Nodes 2.0: a cable from a subgraph's empty input fits everything. Dropped on a text box it went to the node's next
// free picture input, because the editor only looks for the input's small dot. It now goes to the field it is dropped on.
// The dot itself sits on the node's edge and half of it lies outside, where a drop counted as "empty canvas" (zoomed out
// even its centre). A drop close to a dot now goes to that input.
import { app } from "../../scripts/app.js";

const NEAR = 40; // screen pixels
const DOT = 16; // screen pixels around an input's dot

let pressed = null;
window.addEventListener("pointerdown", (e) => { pressed = [e.clientX, e.clientY]; }, true);

/** The plugged inputs whose cables are being dragged. */
function draggedInputs(connector) {
  if (connector.state?.connectingTo !== "input" || !connector.state.draggingExistingLinks) return [];
  const out = [];
  for (const l of connector.inputLinks ?? []) {
    const node = app.canvas.graph?.getNodeById(l.target_id);
    const input = node?.inputs?.[l.target_slot];
    if (input) out.push({ node, input, link: input.link });
  }
  return out;
}

/** Nodes 2.0: the input belonging to the field under the pointer. */
function inputUnderPointer(node, e) {
  if (!Number.isFinite(e?.clientX)) return null;
  const row = document.elementFromPoint(e.clientX, e.clientY)?.closest?.(".lg-node-widget");
  const key = row?.querySelector("[data-slot-key]")?.dataset.slotKey;
  const index = key?.match(/(?:^|-)in-(\d+)$/)?.[1];
  if (index === undefined || row.closest("[data-node-id]")?.dataset.nodeId !== String(node.id)) return null;
  return node.inputs?.[Number(index)] ?? null;
}

/** Nodes 2.0: the input whose dot is next to the pointer (of `only`, or of any node). */
function inputNearPointer(connector, e, only) {
  if (!Number.isFinite(e?.clientX) || connector.state?.connectingTo !== "input") return null;
  let best = null, nearest = DOT;
  for (const dot of document.querySelectorAll("[data-node-id] [data-slot-key]")) {
    const index = dot.dataset.slotKey.match(/(?:^|-)in-(\d+)$/)?.[1];
    if (index === undefined) continue;
    const r = dot.getBoundingClientRect();
    if (!r.width) continue;
    const distance = Math.hypot(e.clientX - r.x - r.width / 2, e.clientY - r.y - r.height / 2);
    if (distance >= nearest) continue;
    const id = dot.closest("[data-node-id]").dataset.nodeId;
    const node = only ?? app.canvas.graph?.nodes.find((n) => String(n.id) === id);
    const input = String(node?.id) === id ? node.inputs?.[Number(index)] : null;
    if (input && connector.isInputValidDrop(node, input)) { nearest = distance; best = { node, input }; }
  }
  return best;
}

function report(lost) {
  const names = lost.map(({ node, input }) => `${input.label || input.localized_name || input.name} (${node.title || node.type})`);
  app.extensionManager?.toast?.add({
    severity: "warn", summary: "Link disconnected", life: 6000,
    detail: `${names.join(", ")} was disconnected. Press Cmd+Z to reconnect.`,
  });
}

app.registerExtension({
  name: "comfyswift.keepCables",
  setup() {
    const connector = app.canvas?.linkConnector;
    if (!connector?.dropOnNothing || !connector.disconnectLinks) return;
    const { dropOnNothing, disconnectLinks } = connector;
    connector.dropOnNothing = function (e, ...rest) {
      const near = pressed && Number.isFinite(e?.clientX) && Math.hypot(e.clientX - pressed[0], e.clientY - pressed[1]) < NEAR;
      // the editor ends the drag itself right after this
      if (near && !e.shiftKey && draggedInputs(this).length) return;
      const hit = this._dropOnInput && inputNearPointer(this, e);
      if (hit) return this._dropOnInput(hit.node, hit.input);
      return dropOnNothing.call(this, e, ...rest);
    };
    const { dropOnNode } = connector;
    if (dropOnNode && connector._dropOnInput) {
      connector.dropOnNode = function (node, e, ...rest) {
        if (this.state?.connectingTo === "input") {
          const input = inputUnderPointer(node, e) ?? inputNearPointer(this, e, node)?.input;
          if (input && this.isInputValidDrop(node, input)) return this._dropOnInput(node, input);
        }
        return dropOnNode.call(this, node, e, ...rest);
      };
    }
    // called when the cable is dropped for good, also after the search box was closed without a choice
    connector.disconnectLinks = function (...args) {
      const before = draggedInputs(this).filter((x) => x.link != null);
      const result = disconnectLinks.apply(this, args);
      // a cable that was put somewhere else in the same step is not lost
      const lost = before.filter(({ node, input }) => input.link == null && node.graph);
      if (lost.length) report(lost);
      return result;
    };
  },
});
