// The editor lives in the same page as the graph. Scope all sizing to the mask editor.
const paletteKey = "comfyswift.maskPalette";
let active;

function compactControls() {
  if (document.getElementById("cs-mask-controls")) return;
  const css = document.createElement("style");
  css.id = "cs-mask-controls";
  css.textContent = `
    [data-testid="mask-editor-root"] {
      --cs-edge: color-mix(in srgb, currentColor 17%, transparent);
      --cs-fill: color-mix(in srgb, currentColor 7%, transparent);
      --cs-active: #2563eb;
    }
    [data-testid="mask-editor-root"] .maskEditor_toolPanelContainer {
      height:46px; width:48px; margin:2px 6px; border-radius:9px; display:grid; place-items:center;
    }
    [data-testid="mask-editor-root"] .maskEditor_toolPanelContainer > div:first-child { width:32px;height:32px }
    [data-testid="mask-editor-root"] .maskEditor_toolPanelContainer svg { width:23px;height:23px }
    [data-testid="mask-editor-root"] .maskEditor_toolPanelContainerSelected {
      background: color-mix(in srgb,var(--cs-active) 24%,transparent);box-shadow:inset 0 0 0 1px var(--cs-edge)
    }
    [data-testid="mask-editor-root"] .maskEditor_toolPanelIndicator {border-radius:4px}
    [data-testid="mask-editor-root"] [data-testid="pointer-zone"] {flex:1;min-width:0}
    [data-testid="mask-editor-root"] [data-testid="pointer-zone"] + div {
      flex:0 0 244px; padding:6px 10px 8px; border-left:1px solid var(--cs-edge);
      scrollbar-width:thin; scrollbar-gutter:stable;
    }
    [data-testid="mask-editor-root"] .maskEditor_sidePanel,
    [data-testid="mask-editor-root"] .maskEditor_sidePanelContainer {height:auto;min-height:0}
    [data-testid="mask-editor-root"] :is(.maskEditor_sidePanelContainer,.maskEditor_sidePanel ~ div) .flex-col,
    [data-testid="mask-editor-root"] .maskEditor_sidePanel ~ .flex-col {gap:5px;padding-bottom:0}
    [data-testid="mask-editor-root"] .maskEditor_sidePanel + div {margin:9px 0 5px;height:1px}
    [data-testid="mask-editor-root"] h3 {margin:4px 0;font-size:13px;font-weight:600;text-align:left;color:inherit}
    [data-testid="mask-editor-root"] .maskEditor_sidePanelContainer > div:has(>h3 + button) {
      display:grid;grid-template-columns:1fr auto;align-items:center;gap:6px 2px
    }
    [data-testid="mask-editor-root"] .maskEditor_sidePanelContainer > div > h3 + button {
      font-size:11px;padding:3px 6px;height:24px;width:auto;min-width:0;border-radius:6px
    }
    [data-testid="mask-editor-root"] .maskEditor_sidePanelContainer > div > div {grid-column:1/-1}
    .maskEditor_sidePanelContainer:has(.cs-shapes) .flex-col:has(>div>input[type=number]) {
      display:grid;grid-template-columns:minmax(0,1fr) 56px;gap:0 10px;align-items:center
    }
    .maskEditor_sidePanelContainer:has(.cs-shapes) div:has(>input[type=number]) {display:contents}
    .maskEditor_sidePanelContainer:has(.cs-shapes) input[type=number] {grid-area:2/2}
    .maskEditor_sidePanelContainer:has(.cs-shapes) div:has(>input[type=range]) {grid-area:2/1}
    .maskEditor_sidePanelContainer:has(.cs-shapes) input[type=range],.cs-mask-settings input[type=range] {width:100%}
    [data-testid="mask-editor-root"] .maskEditor_sidePanelContainer input.w-16 {height:23px;font-size:12px;width:54px;padding:0 3px}
    [data-testid="mask-editor-root"] .maskEditor_sidePanelContainer:not(:has(.cs-shapes)) > .flex-col {
      gap:10px;padding-bottom:4px
    }
    [data-testid="mask-editor-root"] div:has(>input.maskEditor_sidePanelBrushRange) {
      min-height:22px;gap:2px!important;align-items:stretch;justify-content:center
    }
    [data-testid="mask-editor-root"] input[type=range] {
      appearance:auto;min-width:0;width:100%;height:22px;display:block;margin:0;
      padding:0;background:transparent;border:none;accent-color:AccentColor
    }
    [data-testid="mask-editor-root"] input[type=range]::-webkit-slider-thumb {all:revert}
    [data-testid="mask-editor-root"] input[type=range]::-webkit-slider-runnable-track {all:revert}
    [data-testid="mask-editor-root"] input.cs-appkit-slider {opacity:0}
    [data-testid="mask-editor-root"] .maskEditor_sidePanelContainer div:has(>label>input[type=checkbox]) {
      min-height:24px;align-items:center
    }
    [data-testid="mask-editor-root"] .cs-layers {
      padding:0 0 16px; margin-bottom:13px;border-bottom:1px solid var(--cs-edge)
    }
    [data-testid="mask-editor-root"] .cs-layers h3 {margin:5px 0 9px}
    .cs-layer {display:grid;grid-template-columns:32px 1fr;gap:1px;margin-top:1px}
    .cs-layer button,.cs-shapes button {
      appearance:none;display:flex;align-items:center;justify-content:center;height:32px;
      color:inherit;background:var(--cs-fill);border:0;cursor:pointer;font:inherit;font-size:13px
    }
    .cs-layer button[data-layer] {padding:0 12px 0 30px;justify-content:space-between;font-weight:500;line-height:1.2}
    .cs-layer button[data-layer][aria-pressed=true] {
      background:color-mix(in srgb,currentColor 20%,transparent);font-weight:650
    }
    .cs-layer button:not(:disabled):hover,.cs-shapes button:hover {box-shadow:inset 0 0 0 1px var(--cs-edge)}
    .cs-layer button:disabled {cursor:default}
    .cs-layer button:disabled svg {opacity:.55}
    .cs-layer [aria-pressed=false] .cs-eye-open,.cs-layer [aria-pressed=true] .cs-eye-off {display:none}
    .cs-layer .cs-eye-off {opacity:.55}
    [data-testid="mask-editor-root"] canvas.cs-layer-off {visibility:hidden}
    .cs-layer svg,.cs-shapes svg {width:17px;height:17px;flex-shrink:0}
    .cs-mask-settings > :is(h3,div:has(>.maskEditor_sidePanelLayerCheckbox),span:has(+div>.maskEditor_sidePanelLayerCheckbox)) {display:none}
    [data-testid="mask-editor-root"] .cs-mask-settings {
      display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:9px 5px
    }
    .cs-mask-settings > div:has(>input[type=range]) {grid-column:1/-1}
    .cs-mask-settings > div:has(>select) {margin:0;height:26px;width:auto}
    .cs-mask-settings .maskEditor_sidePanelDropdown {font-size:12px;max-width:84px}
    .cs-mask-settings > span {font-size:12px}
    @media (max-height:760px) {
      [data-testid="mask-editor-root"] .cs-layers {padding-bottom:8px;margin-bottom:6px}
      .cs-layer button {height:28px}
      [data-testid="mask-editor-root"] .maskEditor_sidePanelContainer > div:has(.cs-shapes) {row-gap:2px}
    }
    .maskEditor_sidePanel ~ div:has(+.cs-mask-settings) {margin:15px 0 12px}
    .maskEditor_sidePanelContainer div:has(>.cs-shapes)>span {display:none}
    [data-testid="mask-editor-root"] .cs-shapes {
      display:flex;align-items:center;justify-content:space-between;gap:5px;width:100%;height:34px;
      border-radius:9px;padding:2px 6px;background:var(--cs-fill);margin:2px 0 6px
    }
    [data-testid="mask-editor-root"] .cs-shapes button {
      width:30px;height:29px;min-width:0;margin:0;padding:0;border-radius:6px;background:transparent
    }
    .cs-shapes button:nth-child(-n+2)::before {content:"";width:18px;height:18px;border:1px solid currentColor;opacity:.65}
    .cs-shapes button.rounded-full::before {border-radius:50%}
    .cs-shapes button[aria-pressed=true]::before {background:currentColor;opacity:1}
    .cs-shapes i {height:19px;width:1px;background:var(--cs-edge)}
    [data-testid="mask-editor-root"] .cs-shapes button[aria-pressed=true] {
      background:color-mix(in srgb,var(--cs-active) 34%,transparent);box-shadow:inset 0 0 0 1px var(--cs-edge)
    }
    [data-testid="mask-editor-root"] .cs-colors {
      display:grid;grid-template-columns:1fr;order:1;align-items:center;gap:5px;margin-top:6px
    }
    .cs-presets,.cs-swatches {
      grid-column:1/-1;display:grid;grid-template-columns:repeat(9,20px);justify-content:space-between
    }
    .cs-colors :is(button,.cs-more) {display:grid;place-items:center;position:relative;cursor:pointer;padding:0;
      box-sizing:border-box;width:20px;height:20px;min-width:0;border-radius:4px;line-height:1;color:inherit;background:var(--cs-fill);
      border:1px solid var(--cs-edge)}
    .cs-colors :is(button,.cs-more):hover,.cs-colors .cs-more:focus-within {outline:1px solid currentColor}
    .cs-colors button[aria-pressed=true] {box-shadow:inset 0 0 0 1px #111, inset 0 0 0 2px #fff}
    .cs-more input[type=color] {position:absolute;inset:0;opacity:0;width:100%;height:100%;cursor:pointer}
    .cs-colors svg {width:11px;height:11px;display:block}
    [data-testid="mask-editor-root"] .cs-picking, .cs-picking * {cursor:crosshair!important}
    [data-testid="mask-editor-root"]:has(.cs-picking) [data-testid="brush-cursor"] {display:none!important}
    .cs-loupe {pointer-events:none;position:fixed;z-index:2147483647;display:grid;justify-items:center;gap:5px;filter:drop-shadow(0 2px 6px #0008)}
    .cs-loupe[hidden] {display:none}
    .cs-loupe canvas {width:99px;height:99px;box-sizing:content-box;border:2px solid white;border-radius:50%;background:#27272a;image-rendering:pixelated}
    .cs-loupe:before {content:"";position:absolute;top:47px;width:9px;height:9px;box-shadow:0 0 0 1px #fff,0 0 0 2px #000}
    .cs-loupe span {border-radius:6px;background:#14181e;color:white;font:12px/22px ui-monospace,monospace;padding:0 9px}
  `;
  document.head.append(css);
}

function syncColor(container, color) {
  if (!container) return;
  for (const b of container.querySelectorAll("[data-color], [data-preset]")) {
    b.setAttribute("aria-pressed", String((b.dataset.color || b.dataset.preset) === color.toLowerCase()));
  }
}

function installPalette(container, input, store) {
  // Keep the original color well as the actual click target for macOS Colors.
  const presets = document.createElement("div");
  presets.className = "cs-presets";
  presets.setAttribute("role", "group");
  presets.setAttribute("aria-label", "Preset colors");
  container.append(presets);
  const more = document.createElement("div");
  more.className = "cs-more";
  more.title = "More colors…";
  more.innerHTML = svg('<path d="M4 12h.1m7.9 0h.1m7.9 0h.1" stroke-width="3.5"/>');
  input.setAttribute("aria-label", more.title);
  input.title = more.title;
  more.append(input);
  const defaults = ["#b43f31", "#df7b22", "#e7b638", "#739136", "#16835c", "#128c9c", "#2869b7", "#7545a5"];
  function choose(color) {
    store.rgbColor = input.value = color;
    syncColor(container, color);
  }
  for (const color of defaults) {
    const button = swatch(presets, color);
    button.dataset.preset = color;
    button.style.backgroundColor = color;
    button.onclick = () => choose(color);
  }
  presets.append(more);

  let colors = [];
  try {
    const saved = JSON.parse(localStorage.getItem(paletteKey));
    if (Array.isArray(saved)) colors = saved.filter(c => typeof c === "string" && /^#[\da-f]{6}$/i.test(c)).slice(0, 9);
  } catch {}
  const row = document.createElement("div");
  row.className = "cs-swatches";
  row.setAttribute("role", "group");
  row.setAttribute("aria-label", "Saved colors");
  container.append(row);
  function update() {
    localStorage.setItem(paletteKey, JSON.stringify(colors));
    window.comfyswiftSaveSession?.();
    render();
  }
  function swatch(parent, title) {
    const button = document.createElement("button");
    button.type = "button";
    button.title = title;
    button.setAttribute("aria-label", title);
    parent.append(button);
    return button;
  }
  function render() {
    row.replaceChildren();
    // At capacity the ninth saved color takes the place of the add button.
    if (colors.length < 9) {
      const add = swatch(row, "Save current color");
      add.innerHTML = svg('<path d="M12 4v16M4 12h16" stroke-width="2.6"/>');
      add.onclick = () => {
        const color = input.value.toLowerCase();
        if (!colors.includes(color)) { colors.push(color); update(); }
      };
    }
    colors.forEach((color, i) => {
      const button = swatch(row, color + " · Click to use, Option-click to remove");
      button.dataset.color = color;
      button.style.backgroundColor = color;
      button.onclick = event => {
        if (event.altKey) { colors.splice(i, 1); update(); }
        else choose(color);
      };
    });
    syncColor(container, store.rgbColor);
  }
  render();
}

const svg = body => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
  stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
const eye = svg('<g class="cs-eye-open"><path d="M2 12Q12 -3 22 12Q12 27 2 12Z"/><circle cx="12" cy="12" r="3" fill="currentColor"/></g><path class="cs-eye-off" d="M3 3l18 18M9 5Q17 3 22 12l-2 3M5 8l-3 4Q8 21 16 18"/>');
const lock = svg('<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/>');
const brush = svg('<path d="M8 13c-5-1-3 5-6 7 6 1 9-1 9-4z" fill="currentColor"/><path d="m9 12 10-10q4-1 3 3L12 15z" fill="currentColor"/>');
const eraser = svg('<path d="M4 16q-2-2 0-4l9-10 8 7-10 12H9zM8 9l8 7m-6 5h12"/>');
const pipette = svg('<path d="M14 6 5 15l-1 4-2 3 3-2 4-1 9-9M12 5l7 7M15 7l4-4a2 2 0 0 1 3 3l-5 4"/>');

// Forward to the editor's own checkboxes and layer actions. The native
// tool manager maps the two pens and retains the eraser across layers.
function installLayers(editor, store) {
  if (editor.querySelector(".cs-layers")) return;
  const panel = editor.querySelector(".maskEditor_sidePanel");
  const checks = [...editor.querySelectorAll(".maskEditor_sidePanelLayerCheckbox")];
  if (!panel || checks.length !== 3) return;
  const settings = checks[0].parentElement.parentElement;
  const layers = document.createElement("section");
  layers.className = "cs-layers";
  layers.innerHTML = "<h3>Layers</h3>";
  const names = ["Mask Layer", "Paint Layer", "Image Layer"];
  checks.forEach((check, i) => {
    const id = ["mask", "rgb", "image"][i];
    const row = document.createElement("div");
    row.className = "cs-layer";
    row.innerHTML = `<button type="button" data-visibility="${id}" aria-label="${names[i]} visibility">${eye}</button>
      <button type="button" data-layer="${id}">${names[i]}${i === 2 ? lock : ""}</button>`;
    const [toggle, select] = row.children;
    const sync = () => syncVisibility(toggle, check, store);
    toggle.onclick = () => check.click();
    check.addEventListener("change", sync);
    sync();
    if (i === 2) {
      select.disabled = true;
      select.title = "Original image (read-only)";
    } else {
      select.onclick = () => {
        if (store.activeLayer !== id) check.parentElement.querySelector("button")?.click();
      };
    }
    layers.append(row);
  });
  settings.classList.add("cs-mask-settings");
  panel.parentElement.prepend(layers);
  syncMaskControls(editor, store);
}

function syncVisibility(toggle, check, store) {
  toggle.setAttribute("aria-pressed", String(check.checked));
  toggle.title = (check.checked ? "Hide " : "Show ") + toggle.nextElementSibling.textContent;
  // The GPU brush resets canvas opacity after each stroke, including on hidden layers.
  const canvases = { mask: store.maskCanvas, rgb: store.rgbCanvas, image: store.imgCanvas };
  canvases[toggle.dataset.visibility]?.classList.toggle("cs-layer-off", !check.checked);
}

export function syncMaskControls(editor, store) {
  if (!editor || !store) return;
  for (const button of editor.querySelectorAll(".cs-layer [data-layer]:enabled")) {
    button.setAttribute("aria-pressed", String(button.dataset.layer === store.activeLayer));
  }
  for (const button of editor.querySelectorAll("[data-brush-action]")) {
    const erasing = store.currentTool === "eraser";
    button.setAttribute("aria-pressed", String(!active && (button.dataset.brushAction === "eraser") === erasing));
  }
  const check = editor.querySelector(".maskEditor_sidePanelLayerCheckbox");
  syncColor(editor.querySelector(".cs-colors"), store.rgbColor);
  const mask = editor.querySelector('[data-visibility="mask"]');
  if (check && mask) syncVisibility(mask, check, store);
}

function installBrushBar(editor, store, input) {
  const shapes = input.closest(".maskEditor_sidePanelContainer")?.querySelector("button.rounded-full")?.parentElement;
  if (!shapes) return;
  shapes.classList.add("cs-shapes");
  shapes.querySelectorAll("button").forEach(b => b.title = b.getAttribute("aria-label"));
  shapes.append(document.createElement("i"));
  function tool(name, icon) {
    const button = document.createElement("button");
    button.type = "button";
    button.title = name;
    button.setAttribute("aria-label", name);
    button.innerHTML = icon;
    shapes.append(button);
    return button;
  }
  for (const [action, label, icon] of [["brush", "Brush", brush], ["eraser", "Eraser", eraser]]) {
    const button = tool(label, icon);
    button.dataset.brushAction = action;
    button.onclick = () => {
      const mode = action === "eraser" ? "eraser" : store.activeLayer === "rgb" ? "rgbPaint" : "pen";
      editor.querySelector(`[data-tool="${mode}"]`)?.click();
    };
  }
  return tool("Pick a color from the image (Esc to cancel)", pipette);
}

// The native color well still opens the macOS palette.
export function syncEyedropper(editor, store) {
  if (editor && store) {
    compactControls();
    installLayers(editor, store);
  }
  const input = editor?.querySelector('input[type="color"]');
  if (active && (input !== active.input || !active.button.isConnected)) active.stop();
  if (!input || !store || editor.querySelector('[data-testid="mask-eyedropper"]')) return;
  const button = installBrushBar(editor, store, input);
  if (!button) return;
  button.dataset.testid = "mask-eyedropper";
  button.setAttribute("aria-pressed", "false");
  input.parentElement.classList.add("cs-colors");
  installPalette(input.parentElement, input, store);
  syncMaskControls(editor, store);
  button.onclick = () => {
    if (active) return active.stop();
    const zone = store.pointerZone;
    if (!zone || !store.imgCanvas || !store.rgbCanvas) return;
    const controller = new AbortController();
    const options = { capture: true, signal: controller.signal };
    const loupe = document.createElement("div");
    loupe.className = "cs-loupe";
    loupe.hidden = true;
    const pixel = document.createElement("canvas");
    pixel.width = pixel.height = 11;
    const ctx = pixel.getContext("2d", { willReadFrequently: true });
    const hex = document.createElement("span");
    loupe.append(pixel, hex);
    document.body.append(loupe);
    const cursor = zone.style.cursor;
    const visible = store.brushVisible;
    let inside = false;
    const stop = () => {
      controller.abort();
      loupe.remove();
      zone.classList.remove("cs-picking");
      zone.style.cursor = cursor;
      store.brushVisible = visible;
      button.setAttribute("aria-pressed", "false");
      input.value = store.rgbColor;
      active = null;
      syncMaskControls(editor, store);
      if (inside && zone.isConnected) zone.dispatchEvent(new PointerEvent("pointerenter"));
    };
    active = { input, button, stop };
    button.setAttribute("aria-pressed", "true");
    syncMaskControls(editor, store);
    const sample = event => {
      const image = store.imgCanvas;
      const rect = image.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const x = Math.floor((event.clientX - rect.left) * image.width / rect.width);
      const y = Math.floor((event.clientY - rect.top) * image.height / rect.height);
      if (x < 0 || y < 0 || x >= image.width || y >= image.height) return;
      // Only composite the image and RGB paint, not the mask tint or the brush.
      ctx.clearRect(0, 0, 11, 11);
      for (const layer of [image, store.rgbCanvas]) ctx.drawImage(layer, 5 - x, 5 - y);
      const [r, g, b, a] = ctx.getImageData(5, 5, 1, 1).data;
      if (!a) return;
      const color = "#" + [r, g, b].map(v => v.toString(16).padStart(2, "0")).join("");
      if (hex.textContent !== color) hex.textContent = color;
      const left = event.clientX + 128 > innerWidth ? event.clientX - 123 : event.clientX + 20;
      loupe.style.left = Math.max(0, left) + "px";
      loupe.style.top = Math.max(0, Math.min(innerHeight - 136, event.clientY - 52)) + "px";
      return color;
    };
    zone.classList.add("cs-picking");
    zone.style.cursor = "crosshair";
    store.brushVisible = false;
    window.addEventListener("keydown", event => {
      if (event.key !== "Escape") return;
      event.stopImmediatePropagation();
      event.preventDefault();
      stop();
    }, options);
    window.addEventListener("pointerdown", event => {
      if (!zone.contains(event.target) && !button.contains(event.target)) stop();
    }, options);
    for (const name of ["pointerenter", "pointerleave", "pointermove", "pointerdown", "pointerup", "pointercancel"]) {
      zone.addEventListener(name, event => {
        event.stopImmediatePropagation();
        event.preventDefault();
        if (name === "pointercancel") return stop();
        inside = name !== "pointerleave";
        const color = inside && sample(event);
        loupe.hidden = !color;
        input.value = color || store.rgbColor;
        if (name === "pointerup") {
          if (color && event.button === 0) store.rgbColor = color;
          stop();
        }
      }, options);
    }
  };
}
