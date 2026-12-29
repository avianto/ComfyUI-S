// Run with run.swift in a disposable editor. Save creates temporary input images.
const wf = await (await fetch("/templates/sdmlx_inpaint_detailer.json")).json()
await app.loadGraphData(wf)
await sl(600)
const node = app.graph.getNodeById(6)
const command = window.comfyAPI.maskeditor.maskEditorExtension.commands.find(
  c => c.id === "Comfy.MaskEditor.OpenMaskEditor"
)
const el = selector => document.querySelector(selector)
const store = () => el("#vue-app").__vue_app__.config.globalProperties.$pinia._s.get("maskEditor")
const objectTool = () => el('[data-testid="objsel-button"]')
const check = (ok, message) => { if (!ok) throw Error(message) }

async function openEditor() {
  app.canvas.selectNode(node)
  await command.function()
  for (let i = 0; i < 80 && !(objectTool() && store()?.maskCtx); i++) await sl(100)
  await sl(350)
  check(objectTool() && store()?.maskCtx, "Mask editor did not open")
}
function header(name) {
  const dialog = el('[data-testid="mask-editor-root"]').closest('[role="dialog"]')
  const button = [...dialog.querySelectorAll("button")].find(b => (b.title || b.textContent.trim()) === name)
  check(button && !button.disabled, name + " is unavailable")
  button.click()
}
function smooth(value) {
  const slider = el('[data-opt="smooth"]')
  slider.value = String(value)
  slider.dispatchEvent(new Event("input", { bubbles: true }))
}
await openEditor()
const { width: w, height: h } = store().maskCanvas
const read = () => store().maskCtx.getImageData(0, 0, w, h).data.filter((_, i) => i % 4 === 3)
function expectMask(expected, step) {
  const actual = read()
  const i = actual.findIndex((a, i) => a !== expected[i])
  check(i === -1, step + " changed pixel " + i)
}

// A jagged border, a ramp and a pinhole in each opacity band.
const levels = [1, 32, 89, 127, 148, 220, 255]
const image = new ImageData(w, h)
const holes = []
for (let i = 0; i < levels.length; i++) {
  const top = Math.floor((i + 1) * h / 9)
  const bottom = Math.floor((i + 2) * h / 9)
  for (let y = top; y < bottom; y++) {
    for (let x = 50 + (y % 9 < 3 ? 8 : 0); x < w - 55; x++) {
      image.data[(y * w + x) * 4 + 3] = x > w / 2 ? Math.ceil(x - w / 2) : levels[i]
    }
  }
  const hole = Math.floor((top + bottom) / 2) * w + Math.floor(w / 3)
  holes.push(hole)
  image.data[hole * 4 + 3] = 0
}
store().maskCtx.putImageData(image, 0, 0)
store().canvasHistory.saveState()
await sl(120)
const original = read()
objectTool().click()
await sl(180)
smooth(10)
await sl(250)
const preview = read()
check(original.some((a, i) => a && !preview[i]), "Contour did not shrink anywhere")
check(!original.some((a, i) => a && preview[i] && a !== preview[i]), "Changed a surviving opacity")
holes.forEach((p, i) => check(preview[p] === levels[i], "Wrong opacity in hole " + i))
smooth(4)
await sl(150)
smooth(0)
await sl(150)
expectMask(original, "Zero")
smooth(10)
await sl(180)
expectMask(preview, "Repeat")
el('[data-act="discard"]').click()
await sl(180)
expectMask(original, "Discard")

// Intentionally no frame between slider input and Apply or Save.
smooth(10)
el('[data-act="apply"]').click()
await sl(200)
expectMask(preview, "Immediate Apply")
header("Undo")
await sl(300)
expectMask(original, "Undo")
header("Redo")
await sl(300)
expectMask(preview, "Redo")
header("Undo")
await sl(300)
smooth(10)
header("Save")
for (let i = 0; i < 80 && objectTool(); i++) await sl(100)
check(!objectTool(), "Save did not close the editor")
await sl(450)
await openEditor()
expectMask(preview, "Save and reopen")
objectTool().click()
await sl(180)
smooth(8)
await sl(250)
check(read().some((a, i) => a !== preview[i]), "No preview on saved mask")
document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }))
await sl(160)
expectMask(preview, "Escape")
return "PASS mask smoothing, opacity, immediate Apply, history and Save"
