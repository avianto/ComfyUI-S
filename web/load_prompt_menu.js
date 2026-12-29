// ComfyUI-S: 🍏 SDMLX Load Prompt. The editor's menus (Nodes 2.0) show at most 7 entries and scroll the rest; the
// prompt menu of this node has exactly 10, so it is opened tall enough to show all of them.
// The node's optional prompt_number input (INT) is defined by the server and needs nothing here.
import { app } from "../../scripts/app.js";

const TYPE = "SDMLX_LoadPrompt";
const OVERLAY = '[data-testid="widget-select-default-overlay"]';
const TALL = "comfyswift-prompt-menu";

function isPromptCombo(trigger) {
  if (!trigger || trigger.getAttribute("aria-label") !== "prompt") return false;
  const host = trigger.closest(".lg-node[data-node-id]");
  if (!host) return false;
  const node = app.canvas?.graph?.getNodeById?.(host.dataset.nodeId.split(":").pop());
  return (node?.comfyClass || node?.type) === TYPE;
}

function mark(overlay) {
  const open = document.querySelector('[role="combobox"][aria-expanded="true"]');
  if (isPromptCombo(open)) overlay.classList.add(TALL);
}

app.registerExtension({
  name: "ComfySwift.LoadPromptMenu",
  setup() {
    const style = document.createElement("style");
    style.textContent = `
      .${TALL} [data-testid="widget-select-default-viewport"] { max-height: 22rem !important; }
    `;
    document.head.append(style);
    new MutationObserver(records => {
      for (const record of records) for (const el of record.addedNodes) {
        if (el.nodeType !== 1) continue;
        const overlays = el.matches(OVERLAY) ? [el] : el.querySelectorAll(OVERLAY);
        for (const overlay of overlays) {
          mark(overlay);
          requestAnimationFrame(() => mark(overlay)); // the trigger's aria-expanded may follow a frame later
        }
      }
    }).observe(document.body, { subtree: true, childList: true });
  },
});
