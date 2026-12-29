import { app } from "../../../scripts/app.js";

const PROMPT = "SDMLXMSRPrompt";
const REFERENCE = "SDMLXLTX2MSRReferenceLab";
const originals = new WeakMap();
const slotWidgets = new WeakMap();

function installStyle() {
  if (typeof document === "undefined" || document.getElementById("sdmlx-msr-prompt-style")) return;
  const style = document.createElement("style");
  style.id = "sdmlx-msr-prompt-style";
  // Attribute passes through the native WidgetTextarea options. Do not style
  // other text nodes or replace the native editors/value accessors.
  style.textContent = `
    .lg-node-widgets:has(textarea[data-sdmlx-msr-field="global_prompt"]) {
      grid-template-rows: 100px minmax(200px, 1fr) !important;
    }
  `;
  document.head.appendChild(style);
}

function sizeEditors(node) {
  for (const name of ["global_prompt", "local_prompt"]) {
    const widget = node.widgets?.find(w => w.name === name);
    if (!widget) continue;
    widget.options ??= {};
    widget.options["data-sdmlx-msr-field"] = name;
    widget.options.getMinHeight = () => name === "global_prompt" ? 100 : 200;
    widget.options.getMaxHeight = () => name === "global_prompt" ? 100 : undefined;
    widget.element?.setAttribute?.("data-sdmlx-msr-field", name);
  }
}

function compactReference(node) {
  const widget = node.widgets?.find(w => w.name === "local_prompt");
  if (!widget) return;
  let slot = node.inputs?.find(s => s.name === "local_prompt");
  // Older canvas frontends did not create a socket for every native widget.
  if (!slot && typeof node.addInput === "function") {
    node.addInput("local_prompt", "STRING");
    slot = node.inputs?.find(s => s.name === "local_prompt");
  }
  if (!slot) return;
  if (!originals.has(widget)) {
    originals.set(widget, {type: widget.type, hidden: widget.hidden,
      optionsHidden: widget.options?.hidden, computeSize: widget.computeSize});
  }
  if (slot.widget) slotWidgets.set(slot, slot.widget);
  const linked = typeof node.isInputConnected === "function"
    ? node.isInputConnected(node.inputs.indexOf(slot))
    : slot.link != null || (slot.links?.length ?? 0) > 0;
  // Keep historic inline prompts editable when they are not wired externally.
  // Promoted subgraph widgets keep their native presentation.
  const compact = slot.widgetId === undefined && (linked || !String(widget.value ?? "").trim());
  const original = originals.get(widget);
  widget.options ??= {};
  widget.type = compact ? "hidden" : original.type;
  widget.hidden = compact ? true : original.hidden;
  widget.options.hidden = compact ? true : original.optionsHidden;
  widget.computeSize = compact ? () => [0, -4] : original.computeSize;
  if (widget.element) widget.element.hidden = compact;
  if (compact) delete slot.widget;
  else slot.widget = slotWidgets.get(slot) ?? {name: "local_prompt"};
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "sdmlx.MSRPrompt",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (![PROMPT, REFERENCE].includes(nodeData.name)) return;
    if (nodeType.prototype.sdmlxMSRPromptHooked) return;
    nodeType.prototype.sdmlxMSRPromptHooked = true;
    if (nodeData.name === PROMPT) installStyle();
    const refresh = nodeData.name === PROMPT ? sizeEditors : compactReference;
    for (const name of ["onNodeCreated", "onConfigure", "onConnectionsChange"]) {
      const original = nodeType.prototype[name];
      nodeType.prototype[name] = function (...args) {
        const result = original?.apply(this, args);
        refresh(this);
        // Core configure/connection hooks can restore socket/widget metadata.
        setTimeout(() => refresh(this), 0);
        return result;
      };
    }
  },
});
