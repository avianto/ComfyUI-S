// Run with run.swift in a disposable editor. Stub only the selection service so no model downloads are needed.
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
await openEditor()
await sl(350)
const st = store(), zone = st.pointerZone
function pointer(type, x, y, down, modifiers = {}) {
  const box = st.imgCanvas.getBoundingClientRect()
  zone.dispatchEvent(new PointerEvent('pointer' + type, {
    ...modifiers, pointerId: 1, pointerType: 'mouse', button: 0, buttons: down ? 1 : 0,
    pressure: down ? 0.5 : 0, bubbles: true, cancelable: true,
    clientX: box.x + (x + .5) * box.width / st.imgCanvas.width,
    clientY: box.y + (y + .5) * box.height / st.imgCanvas.height,
  }))
}
const {api} = await import('/scripts/api.js')
const real = api.fetchApi
const prompts = []
api.fetchApi = async function(path, options) {
  if (path.endsWith('/objectselect/status')) return Response.json({apple:{available:true,state:'ready'}})
  if (path.includes('/objectselect/encode')) return Response.json({id:'test',seconds:0})
  if (path.endsWith('/objectselect/predict')) {
    prompts.push(JSON.parse(options.body))
    const {width:w, height:h} = st.imgCanvas
    return new Response(new Uint8Array(w*h), {headers:{'X-Mask-Width':String(w),'X-Mask-Height':String(h)}})
  }
  return real.call(this, path, options)
}
try {
  objectTool().click()
  await sl(250)
  el('button[data-engine=apple]').click()
  await sl(200)
  const gesture = async (drag, mod = {})=>{
    pointer('down', 130, 180, true,mod)
    if (drag) pointer('move', 260, 340, true,mod)
    pointer('up', drag ? 260 : 130, drag ? 340 : 180, false,mod)
    await sl(150)
    return prompts.at(-1)
  }
  check((await gesture(true)).box?.length===4, 'Rectangle')
  el('button[data-drag=brush]').click()
  check((await gesture(true)).strokes[0]?.length === 2,'Brush')
  check((await gesture(false)).labels[0]===1,'Correct')
  check((await gesture(false,{altKey:true})).labels[1]===0,'Exclude')
  el('button[data-drag=box]').click()
  check((await gesture(true,{shiftKey:true})).strokes.length===2,'Shift-brush')
} finally {
  api.fetchApi = real
}
return 'PASS Apple rectangle, brush, corrections, Shift-drag'
