// The range inputs stay in the document as the source of truth for Vue.
// In a browser or when a row is clipped, use the platform's form control.
const bridge = window.webkit?.messageHandlers?.maskEditorSliders;
let mounted, dispose, nextID = 0;

export function bindMaskSliders(editor) {
  const panel = editor?.querySelector(".maskEditor_sidePanel")?.parentElement;
  if (!bridge || mounted === panel) return;
  dispose?.();
  mounted = panel;
  if (!panel) return;

  const ids = new WeakMap(), inputs = new Map();
  let frame = 0, last = "";
  function refresh() {
    frame = 0;
    const items = [];
    inputs.clear();
    for (const input of panel.querySelectorAll('input[type="range"]')) {
      const r = input.getBoundingClientRect();
      // Leave obscured or partially scrolled rows to the clipped web view.
      const visible = r.height > 0 && [r.top + 1, r.bottom - 1].every(y =>
        document.elementFromPoint(r.left + r.width / 2, y) === input);
      input.classList.toggle("cs-appkit-slider", visible);
      if (!visible) continue;
      if (!ids.has(input)) ids.set(input, ++nextID);
      const id = ids.get(input);
      inputs.set(id, input);
      const label = input.parentElement.querySelector("span")?.textContent ||
        input.parentElement.parentElement.querySelector("span")?.textContent || "Slider";
      items.push({ id, label, min: +input.min, max: +input.max, value: +input.value,
        rect: [r.x, r.y, r.width, r.height] });
    }
    const dark = document.documentElement.classList.contains("dark-theme") ||
      parseInt(getComputedStyle(panel).color.match(/\d+/)?.[0]) > 128;
    const state = { width: innerWidth, dark, items };
    const key = JSON.stringify(state);
    if (last !== key) bridge.postMessage(state);
    last = key;
  }
  function schedule() {
    if (!frame) frame = requestAnimationFrame(refresh);
  }
  window.comfyMaskRangeInput = (id, value) => {
    const input = inputs.get(id);
    if (!input?.isConnected) return;
    const previous = input.value;
    input.value = value; // let the input enforce its own min, max and step
    if (input.value !== previous) input.dispatchEvent(new Event("input", { bubbles: true }));
  };
  const events = new AbortController();
  for (const type of ["scroll", "resize", "input", "change", "click", "pointerup", "keydown", "wheel", "transitionend"]) {
    window.addEventListener(type, schedule, { capture: true, signal: events.signal });
  }
  window.addEventListener("pointermove", e => {
    if (e.buttons && !e.target.closest?.('[data-testid="pointer-zone"]')) schedule();
  }, { capture: true, signal: events.signal });
  const resize = new ResizeObserver(schedule);
  resize.observe(panel);
  const changes = new MutationObserver(schedule);
  changes.observe(panel, { subtree: true, childList: true, attributes: true, attributeFilter: ["value", "class", "style"] });
  schedule();
  dispose = () => {
    cancelAnimationFrame(frame);
    resize.disconnect();
    changes.disconnect();
    events.abort();
    delete window.comfyMaskRangeInput;
    bridge.postMessage({ width: innerWidth, items: [] });
    dispose = null;
  };
}
