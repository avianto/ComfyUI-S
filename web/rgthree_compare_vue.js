// ComfyUI-Swift: "Image Comparer (rgthree)" under Nodes 2.0.
// rgthree draws its comparer itself on the LiteGraph canvas and follows the mouse over the whole node. Nodes 2.0 puts
// that widget into a compatibility box that is only redrawn on value changes and gets no mouse moves, so the slider
// does not work there (same in the original ComfyUI). The server sends the same ui output as the core node
// "Compare Images" (a_images / b_images), so the node also gets the editor's built-in compare widget: it is shown on
// Nodes 2.0 only, rgthree's own widget on the classic canvas only. Neither is saved differently: the added widget is
// not serialized, so old workflows load and save as before.
import { app } from "../../scripts/app.js";

const TYPE = "Image Comparer (rgthree)";
const VUE_ONLY = { canvas: "never", vueNode: "shown", panel: "never" };
const CANVAS_ONLY = { canvas: "shown", vueNode: "never", panel: "never" };

function setSurfaces(widget, surfaces) {
  // the options setter re-derives where the widget is shown
  widget.options = { ...(widget.options ?? {}), surfaces };
}

app.registerExtension({
  name: "ComfySwift.RgthreeCompareVue",
  nodeCreated(node) {
    if (node.comfyClass !== TYPE) return;
    // rgthree adds its widget in onNodeCreated, which runs after this hook: add ours behind it
    queueMicrotask(() => addCompareWidget(node));
  },
});

function addCompareWidget(node) {
  const make = window.comfyAPI?.widgets?.ComfyWidgets?.IMAGECOMPARE;
  if (!make || node.widgets?.some((w) => w.name === "compare_view")) return;
  const rg = node.widgets?.find((w) => w.name === "rgthree_comparer");
  try {
    const { widget } = make(node, "compare_view", ["IMAGECOMPARE", { socketless: true }], app);
    widget.serialize = false;
    setSurfaces(widget, VUE_ONLY);
    if (rg) setSurfaces(rg, CANVAS_ONLY);
  } catch (e) {
    console.warn("[ComfySwift] Could not create the rgthree comparison widget:", e);
  }
}
