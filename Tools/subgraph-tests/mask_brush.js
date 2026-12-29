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
await openEditor()
await sl(350)
const st = store(), zone = st.pointerZone
const dialog = el('[data-testid="mask-editor-root"]').closest('[role="dialog"]')
const disabled = name => [...dialog.querySelectorAll('button')].find(b => b.title === name)?.disabled
const pixels = ctx => ctx.getImageData(0, 0, ctx.canvas.width, ctx.canvas.height).data
const equal = (a, b) => a.length === b.length && a.every((v, i) => v === b[i])
function pointer(type, x, y, down) {
  const box = st.imgCanvas.getBoundingClientRect()
  zone.dispatchEvent(new PointerEvent('pointer' + type, {
    pointerId: 1, pointerType: 'mouse', button: 0, buttons: down ? 1 : 0,
    pressure: down ? 0.5 : 0, bubbles: true, cancelable: true,
    clientX: box.x + (x + .5) * box.width / st.imgCanvas.width,
    clientY: box.y + (y + .5) * box.height / st.imgCanvas.height,
  }))
}
async function stroke(y) {
  const index = st.canvasHistory.currentStateIndex
  pointer('down', 210, y, true)
  await sl(60)
  pointer('move', 230, y, true)
  await sl(60)
  pointer('up', 230, y, false)
  for (let i = 0; i < 80 && index === st.canvasHistory.currentStateIndex; i++) await sl(50)
  await sl(100)
  check(st.canvasHistory.currentStateIndex === index + 1, 'Expected one brush history step')
}
async function verify(ctx) {
  const before = pixels(ctx)
  await stroke(345)
  const one = pixels(ctx)
  check(!equal(before, one), 'No paint on ' + st.activeLayer)
  check(disabled('Redo'), 'Redo after new stroke')
  await stroke(410)
  const two = pixels(ctx)
  check(!equal(one, two), 'Second brush stroke missing')
  header('Undo')
  await sl(100)
  check(equal(pixels(ctx), one), 'Arrow did not undo one stroke')
  header('Undo')
  await sl(100)
  check(equal(pixels(ctx), before) && disabled('Undo'), 'Undo to start')
  header('Redo')
  await sl(100)
  check(equal(pixels(ctx), one), 'Redo failed')
  header('Undo')
  await sl(100)
}
await verify(st.maskCtx)
el('[data-tool="rgbPaint"]').click()
await sl(200)
await verify(st.rgbCtx)
const dropper = () => el('[data-testid="mask-eyedropper"]')
const color = st.colorInput
check(dropper() && color?.isConnected && color.type === 'color', 'Color picker or eyedropper missing')
const original = st.rgbColor
const index = st.canvasHistory.currentStateIndex
dropper().click()
pointer('move', 210, 345, false)
check(getComputedStyle(zone).cursor === 'crosshair' && dropper().getAttribute('aria-pressed') === 'true', 'Picker feedback')
check(/^#[a-f0-9]{6}$/i.test(el('.cs-loupe:not([hidden]) span')?.textContent), 'Magnified color missing')
document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }))
check(!el('.cs-loupe') && dropper()?.getAttribute('aria-pressed') === 'false' && st.rgbColor === original, 'Cancel')
const hex = data => '#' + Array.from(data.slice(0,3), c => c.toString(16).padStart(2, '0')).join('')
async function pick(expected, x, y) {
  const index = st.canvasHistory.currentStateIndex
  pointer('leave', x, y, false)
  dropper().click()
  pointer('enter', x, y, false)
  pointer('move', x, y, false)
  pointer('down', x, y, true)
  pointer('up', x, y, false)
  await sl(200)
  check(st.rgbColor.toLowerCase() === expected && color.value === expected, 'Picked ' + st.rgbColor + ' instead of ' + expected)
  check(st.canvasHistory.currentStateIndex === index, 'Eyedropper added a stroke')
  check(st.brushVisible && zone.style.cursor === 'none', 'Brush cursor not restored')
}
await pick(hex(st.imgCtx.getImageData(210, 345, 1, 1).data), 210, 345)
st.rgbColor = '#1ac1ac'
st.brushSettings.opacity = 1
await stroke(345)
st.rgbColor = '#abcdef'
// Locate an actual solid painted pixel, independent of WebKit's synthetic pointer offsets.
const data = pixels(st.rgbCtx)
const i = data.findIndex((a, i) => i % 4 === 3 && a === 255)
check(i >= 0, 'No opaque paint')
const pixel = (i - 3) / 4
await pick('#1ac1ac', pixel % st.rgbCanvas.width, Math.floor(pixel / st.rgbCanvas.width))
header('Undo')
await sl(150)
check(st.canvasHistory.currentStateIndex === index, 'Undo after picker')
const add = () => el('.cs-swatches button')
const swatch = () => el('.cs-swatches [data-color]')
add().click()
add().click()
check(document.querySelectorAll('.cs-swatches [data-color]').length === 1, 'Duplicate color')
check(await window.comfyswiftSaveSession(), 'Session save failed')
const saved = await (await fetch('/api/userdata/comfyswift%2Fstorage.json')).json()
check(JSON.parse(saved['comfyswift.maskPalette'])[0] === '#1ac1ac', 'Palette not saved')
st.rgbColor = '#abcdef'
await sl(100)
swatch().click()
check(st.rgbColor === '#1ac1ac', 'Recall palette color')
swatch().dispatchEvent(new MouseEvent('click', { altKey: true }))
check(!swatch() && st.canvasHistory.currentStateIndex === index, 'Remove palette color')

const presets = [...dialog.querySelectorAll('.cs-presets [data-preset]')]
check(presets.length === 8 && new Set(presets.map(b => b.dataset.preset)).size === 8, 'Preset count')
check(el('.cs-presets > :last-child input[type="color"]') === color, 'Palette should open from More')
const center = element => {
  const box = element.getBoundingClientRect()
  return [box.x + box.width / 2, box.y + box.height / 2]
}
check(!el('.cs-current'), 'Extra color well next to the label')
const more = el('.cs-more')
for (const button of [add(), more]) {
  const icon = button.querySelector('svg')
  check(center(button).every((n, i) => Math.abs(n - center(icon)[i]) <= 1), 'Palette icon is off-center')
  check(icon.getBoundingClientRect().width <= 12, 'Palette icon is oversized')
}
function checkPaletteGrid() {
  const top = [...presets, more].map(b => b.getBoundingClientRect())
  const bottom = [...dialog.querySelectorAll('.cs-swatches button')].map(b => b.getBoundingClientRect())
  check(bottom.length <= 9 && bottom.every((b, i) => b.x === top[i].x && b.y === bottom[0].y), 'Palette columns misaligned')
  // The headless dialog may still have the opening scale transform.
  const cells = dialog.querySelectorAll('.cs-presets > *, .cs-swatches > *')
  check([...cells].every(b => b.offsetWidth === 20 && b.offsetHeight === 20), 'Palette size mismatch')
  check([...top, ...bottom].every(b => Math.abs(b.width - top[0].width) < 0.01 && Math.abs(b.height - top[0].height) < 0.01), 'Uneven rendered palette')
}
checkPaletteGrid()
presets[2].click()
await sl(100)
check(color.value === presets[2].dataset.preset && st.rgbColor === color.value, 'Preset not applied')
check(!swatch() && el('.cs-swatches').getBoundingClientRect().top >= el('.cs-presets').getBoundingClientRect().bottom, 'Saved colors row')
add().click()
check(swatch().dataset.color === st.rgbColor, 'Save preset to personal palette')
checkPaletteGrid()
for (let i = 0; i < 8; i++) {
  color.value = '#01234' + i
  add().click()
  checkPaletteGrid()
}
check(dialog.querySelectorAll('.cs-swatches [data-color]').length === 9, 'Saved color capacity changed')
swatch().dispatchEvent(new MouseEvent('click', { altKey: true }))
check(add().querySelector('svg'), 'Add button missing after freeing a slot')
checkPaletteGrid()
for (let i = 0; i < 8; i++) swatch().dispatchEvent(new MouseEvent('click', { altKey: true }))
presets[2].click()
check(!swatch() && presets[2].isConnected && st.canvasHistory.currentStateIndex === index, 'Keep presets independent')

// Put both layers at the same coordinates. A visual check alone cannot tell
// whether erasing the color also changed the mask underneath.
async function tool(name) {
  el('[data-tool="' + name + '"]').click()
  await sl(120)
  check(st.currentTool === name, 'Could not select ' + name)
}
const layer = name => el('[data-layer="' + name + '"]')
function erasing(name) {
  check(st.currentTool === 'eraser' && st.activeLayer === name, 'Wrong eraser layer ' + st.activeLayer)
  check(layer(name)?.getAttribute('aria-pressed') === 'true' && layer(name).offsetWidth > 0, 'Wrong layer shown')
  check(el('[data-brush-action="eraser"]').getAttribute('aria-pressed') === 'true', 'Eraser highlight')
}
const coverage = data => data.reduce((sum, a, i) => i % 4 === 3 ? sum + a : sum, 0)
await stroke(345)
const paint = pixels(st.rgbCtx)
await tool('pen')
await stroke(345)
const mask = pixels(st.maskCtx)
await tool('rgbPaint')
await tool('eraser')
erasing('rgb')
await stroke(345)
check(coverage(pixels(st.rgbCtx)) < coverage(paint), 'Paint survived color erase')
check(equal(pixels(st.maskCtx), mask), 'Color eraser changed mask')
header('Undo')
await sl(150)
check(equal(pixels(st.rgbCtx), paint), 'Undo color erase')
await tool('pen')
await tool('eraser')
erasing('mask')
const beforeSwitch = st.canvasHistory.currentStateIndex
layer('rgb').click()
await sl(120)
erasing('rgb')
check(st.canvasHistory.currentStateIndex === beforeSwitch, 'Changing eraser layer created history')
await stroke(345)
const erased = pixels(st.rgbCtx)
check(coverage(erased) < coverage(paint) && equal(pixels(st.maskCtx), mask), 'Explicit color erase')
layer('mask').click()
await sl(120)
erasing('mask')
await stroke(345)
check(coverage(pixels(st.maskCtx)) < coverage(mask) && equal(pixels(st.rgbCtx), erased), 'Explicit mask erase')
const brushAction = action => el('[data-brush-action="' + action + '"]')
const eye = name => el('[data-visibility="' + name + '"]')
check(layer('image').disabled, 'Original image must be read-only')
for (const [name, canvas] of [['image', st.imgCanvas], ['rgb', st.rgbCanvas], ['mask', st.maskCanvas]]) {
  eye(name).click()
  await sl(80)
  check(eye(name).getAttribute('aria-pressed') === 'false' && canvas.style.opacity === '0', 'Hide ' + name)
  erasing('mask')
  eye(name).click()
  await sl(80)
  check(eye(name).getAttribute('aria-pressed') === 'true' && Number(canvas.style.opacity) > 0, 'Show ' + name)
}
const selected = name => el('[data-tool="' + name + '"]').classList.contains('maskEditor_toolPanelContainerSelected')
brushAction('brush').click()
await sl(100)
check(selected('pen') && st.activeLayer === 'mask', 'Brush on mask')
layer('rgb').click()
await sl(100)
check(selected('rgbPaint') && st.activeLayer === 'rgb', 'Brush on paint')
brushAction('eraser').click()
await sl(100)
erasing('rgb')
check(selected('eraser'), 'Left eraser state')
await tool('rgbPaint')
check(color.offsetWidth > 0 && brushAction('brush').getAttribute('aria-pressed') === 'true', 'Return to paint')
const shapes = dialog.querySelectorAll('.cs-shapes button:not([data-brush-action]):not([data-testid])')
const shape = st.brushSettings.type
shapes[1].click()
await sl(80)
check(st.brushSettings.type !== shape && st.activeLayer === 'rgb', 'Square brush')
shapes[0].click()
await sl(80)
check(st.brushSettings.type === shape, 'Round brush')
for (const name of ['paintBucket', 'colorSelect']) {
  await tool(name)
  check(st.activeLayer === 'mask', name + ' needs mask')
  const sliders = [...dialog.querySelectorAll('.maskEditor_sidePanel input[type=range]')]
  check(sliders.length >= 2, name + ' sliders missing')
  for (const slider of sliders) {
    const rect = slider.getBoundingClientRect()
    const label = slider.parentElement.querySelector('span').getBoundingClientRect()
    check(rect.top >= label.bottom && rect.height >= 20, name + ' slider overlaps its label')
  }
}
layer('rgb').click()
await sl(120)
check(selected('rgbPaint') && dropper()?.offsetWidth && layer('rgb').offsetWidth, 'Restore brush settings after bucket')
return 'PASS mask/RGB history, palette, loupe, layer switching, erasing, visibility, shapes and toolbar sync'
