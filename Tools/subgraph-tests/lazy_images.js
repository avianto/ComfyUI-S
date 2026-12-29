// Run with run.swift against a disposable server with cat-small.png in input.
// Exercises actual widget clicks and the same definition refresh as R.
const {api} = await import('/scripts/api.js')
const check = (v, msg) => { if (!v) throw Error(msg) }
const until = async (fn, msg) => {
  for (let i = 0; i < 80; i++) { const item = fn(); if (item) return item; await sl(50) }
  throw Error(msg)
}
const original = api.fetchApi
const lists = []
api.fetchApi = function(path, ...args) {
  if (path.startsWith('/sdmlx/image-browser?')) lists.push(path)
  return original.call(this, path, ...args)
}
const folder = 'test-images-' + Date.now()
const sample = await (await api.fetchApi('/view?type=input&filename=cat-small.png')).blob()
async function upload(name) {
  const data = new FormData()
  data.append('subfolder', folder)
  data.append('image', sample, name)
  const response = await api.fetchApi('/upload/image', {method:'POST', body:data})
  check(response.ok && (await response.json()).name === name, 'Upload failed')
}
const names = ['LoadImage', 'SDMLX_LoadImageScale', 'SDMLX_LoadImageAdvanced']
const image = node => node.widgets.find(w => w.name === 'image')
const click = (node, x) => {
  const e = new PointerEvent('pointerdown', {clientX:220, clientY:180, view:window, button:0, bubbles:true})
  e.canvasX = node.pos[0] + x
  return image(node).onClick({e, node, canvas:app.canvas})
}
try {
  await upload('img2.png')
  await upload('img10.png')
  for (const vue of [false, true]) {
    const start = lists.length
    await app.ui.settings.setSettingValueAsync('Comfy.VueNodes.Enabled', vue)
    app.graph.clear()
    app.canvas.ds.scale = 1
    app.canvas.ds.offset = [0,0]
    for (const [i, name] of names.entries()) {
      const node = LiteGraph.createNode(name)
      node.pos = [20 + 350*i, 100]
      app.graph.add(node)
      image(node).value = folder + '/img2.png'
      image(node).callback(image(node).value)
    }
    await app.loadGraphData(app.graph.serialize())
    const nodes = app.graph._nodes
    await until(() => nodes.length === 3 && nodes.every(n => n.imgs?.length), 'Missing restored preview')
    await app.refreshComboInNodes()
    check(lists.length === start, 'Creation, restore or refresh scanned images')
    if (!vue) await upload('img1.png')
    for (const node of nodes) {
      const w = image(node)
      check(w.value === folder + '/img2.png', node.type + ' lost its selection')
      if (vue) {
        const button = await until(() => {
          const host = [...document.querySelectorAll('.lg-node')].find(el => el.dataset.nodeId?.split(':').pop() === String(node.id))
          return host?.querySelector('input[type=file]')?.closest('[data-testid=node-widget]')?.querySelector('button')
        }, node.type + ' missing dropdown')
        button.click()
      } else await click(node, 120)
      const menu = await until(() => document.querySelector('.litecontextmenu .sdmlx-menu-entry')?.parentElement, node.type + ' missing menu')
      const items = [...menu.querySelectorAll('.sdmlx-menu-entry')]
      check(items.map(el => el.dataset.value).join(',') === [1,2,10].map(i => folder + '/img' + i + '.png').join(','), 'Wrong order or folder')
      items[0].click()
      await until(() => w.value === folder + '/img1.png', node.type + ' selection failed')
      LiteGraph.closeAllContextMenus?.()
      if (!vue) {
        await click(node, node.size[0]-22)
        check(w.value === folder + '/img2.png', node.type + ' arrow failed')
      }
    }
  }
  return 'PASS restore, upload, R, folder order, selection and arrows for three image nodes in classic and Nodes 2.0'
} finally { api.fetchApi = original }
