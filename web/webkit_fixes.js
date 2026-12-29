// ComfyUI-S: WebKit fixes for the editor (the app's web view and Safari; Chrome is not affected).
import { app } from "../../scripts/app.js";

const isWebKit = /AppleWebKit/.test(navigator.userAgent) && !/Chrome|Chromium|Edg\//.test(navigator.userAgent);

// Nodes 2.0, dragging a node: WebKit starts a text selection under the moving pointer, and as it sweeps across the other
// nodes their text fields, number fields and prompts light up blue and go dark again (seen frame by frame in a screen
// recording; panning the canvas and the classic canvas do not select text). Chrome does not select while the editor
// drags. While a node is dragged from anywhere but a text or number field, nothing on the page can be selected, the
// fields ignore the pointer and the field that had the focus loses it.
if (isWebKit) {
  const style = document.createElement("style");
  style.id = "comfyswift-webkit-fixes";
  style.textContent =
    // Keep the selected node on one compositing layer across repeated drags.
    // Promoting it only when cursor-grabbing appears can leave the previously
    // selected outline and body painted at the starting position until release.
    ".lg-node.outline-foreground, .lg-node[data-comfyswift-group-member] { will-change: transform; }" +
    "html.comfyswift-node-drag, html.comfyswift-node-drag * { -webkit-user-select: none !important; user-select: none !important; }" +
    // text and number fields keep their own selection in WebKit; the dragged pointer must not reach them
    " html.comfyswift-node-drag :is(input, textarea, [contenteditable]) { pointer-events: none !important; }";
  document.head.appendChild(style);

  // Dragging a group title also moves nodes without a selection outline. LiteGraph
  // computes group.nodes when selecting the group, before the first movement.
  // Keep the layer across repeated drags, and release it on deselection.
  app.registerExtension({
    name: "comfyswift.groupLayers",
    setup() {
      const canvas = app.canvas;
      const previous = canvas.onSelectionChange;
      let hasGroup = false;
      canvas.onSelectionChange = function (...args) {
        const result = previous?.apply(this, args);
        const ids = new Set();
        for (const item of this.selectedItems) {
          if (typeof item.recomputeInsideNodes !== "function") continue;
          for (const node of item.nodes) ids.add(String(node.id));
        }
        if (hasGroup || ids.size) {
          for (const el of document.querySelectorAll(".lg-node[data-node-id]")) {
            // Inside a subgraph the node ID is prefixed by the graph path.
            el.toggleAttribute("data-comfyswift-group-member", ids.has(el.dataset.nodeId.split(":").pop()));
          }
          hasGroup = ids.size > 0;
        }
        return result;
      };
    },
  });

  let dragging = false;
  const editable = 'input, textarea, select, [contenteditable=""], [contenteditable="true"]';
  document.addEventListener(
    "pointerdown",
    (e) => {
      const t = e.target;
      if (e.button !== 0 || !t?.closest?.(".lg-node") || t.closest(editable)) return;
      dragging = true;
      document.documentElement.classList.add("comfyswift-node-drag");
      // a field that still has the focus would extend its selection as the pointer moves
      const a = document.activeElement;
      if (a?.matches?.(editable)) a.blur();
      window.getSelection()?.removeAllRanges();
    },
    true,
  );
  document.addEventListener("selectstart", (e) => { if (dragging) e.preventDefault(); }, true);
  for (const type of ["pointerup", "pointercancel"]) {
    window.addEventListener(
      type,
      () => {
        if (!dragging) return;
        dragging = false;
        document.documentElement.classList.remove("comfyswift-node-drag");
      },
      true,
    );
  }
}

// Video previews (Save Video, Video Combine, assets) use <video preload="metadata"> and stay hidden behind a loading
// placeholder until "loadeddata" fires. Chrome loads the first frame anyway; WebKit stops at the metadata (readyState 1),
// so "loadeddata" never comes and the node shows no video. Re-setting the current position makes WebKit decode the
// first frame (only a few range requests, not the whole file), which fires "loadeddata".
if (isWebKit) {
  const showFirstFrame = (v) => {
    if (v instanceof HTMLVideoElement && v.readyState === 1 && v.preload !== "none") v.currentTime = v.currentTime;
  };
  document.addEventListener("loadedmetadata", (e) => showFirstFrame(e.target), true);
  document.querySelectorAll("video").forEach(showFirstFrame);
}

// Playing a video inside a node (Save Video preview): in WebKit a click on the player (center button, play button,
// playhead) is swallowed when the pointerdown also reaches the node's own drag/select handlers; the player then reacts
// only now and then. Chrome is not affected. The player keeps its pointerdown to itself; the node is still dragged
// and selected by its title and border.
if (isWebKit) {
  const keepPointer = (v) => {
    if (!(v instanceof HTMLVideoElement) || v.dataset.comfyswiftPointer || !v.closest(".lg-node")) return;
    v.dataset.comfyswiftPointer = "1";
    v.addEventListener("pointerdown", (e) => { if (v.controls) e.stopPropagation(); });
  };
  for (const type of ["loadstart", "loadedmetadata"]) document.addEventListener(type, (e) => keepPointer(e.target), true);
  document.querySelectorAll(".lg-node video").forEach(keepPointer);
}
