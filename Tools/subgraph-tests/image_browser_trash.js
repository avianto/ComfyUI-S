// Run with run.swift in a disposable editor. No deletion request leaves the test.
const { openImageBrowser } = await import('/extensions/sdmlx/js/sdmlx_image_browser.js')
const { api } = await import('/scripts/api.js')
const original = api.fetchApi
const requests = []
const check = (v, msg) => { if (!v) throw Error(msg) }
api.fetchApi = async function(path, options) {
  if (path === '/sdmlx/image-browser/trash') {
    requests.push(JSON.parse(options.body))
    return Response.json({trashed: true})
  }
  return original.call(this, path, options)
}
const dialog = openImageBrowser({widgets: [{name: 'image', value: 'cat-small.png'}]})
try {
  const find = sel => dialog.querySelector(sel)
  for (let n = 0; n < 80 && !find('.sdmlx-trash'); n++) await sl(50)
  const size = find('input[type=range]')
  const crosses = dialog.querySelectorAll('.sdmlx-trash')
  check(crosses.length >= 2 && find('.sdmlx-current') && !find('.sdmlx-current + .sdmlx-trash'), 'Missing cards or unprotected selection')
  crosses[0].click()
  crosses[1].click()
  check(dialog.querySelectorAll('.sdmlx-confirm').length === 1, 'Multiple panels')
  const panel = find('.sdmlx-confirm')
  const [cancel, remove] = panel.querySelectorAll('button')
  check(cancel.textContent === 'Cancel' && remove.textContent === 'Delete' && remove.title.includes('Trash'), 'Actions')
  check(document.activeElement === cancel, 'Cancel must have focus')
  for (let n = +size.min; n <= +size.max; n += +size.step) {
    size.value = n
    size.dispatchEvent(new Event('input'))
    const bounds = panel.getBoundingClientRect()
    const x = crosses[1].getBoundingClientRect()
    const del = remove.getBoundingClientRect()
    check(del.top >= x.bottom || del.right <= x.left || del.left >= x.right, 'Double-click risk at ' + n)
    for (const b of [cancel, remove]) {
      const r = b.getBoundingClientRect()
      check(r.width >= 64 && r.height >= 30 && b.scrollWidth <= b.clientWidth && b.scrollHeight <= b.clientHeight, 'Button size at ' + n)
      check(r.top >= bounds.top && r.bottom <= bounds.bottom && r.left >= bounds.left && r.right <= bounds.right, 'Overflow at ' + n)
    }
    if (n === +size.min) check(del.top > cancel.getBoundingClientRect().bottom, 'Stack on smallest cards')
    if (n === +size.max) check(del.top === cancel.getBoundingClientRect().top, 'Row on large cards')
  }
  cancel.click()
  check(!find('.sdmlx-confirm') && requests.length === 0, 'Cancel')
  crosses[1].click()
  const escape = new Event('cancel', {cancelable: true})
  dialog.dispatchEvent(escape)
  check(escape.defaultPrevented && !find('.sdmlx-confirm') && dialog.open && requests.length === 0, 'Escape')
  crosses[1].click()
  const filename = crosses[1].parentElement.querySelector('img').alt
  find('.sdmlx-danger').click()
  await sl(100)
  check(requests.length === 1 && requests[0].filename === filename && !crosses[1].isConnected, 'Wrong delete target')
  return 'PASS responsive Delete / Cancel, selection, double-click, Escape, trash target'
} finally {
  api.fetchApi = original
  dialog.close()
}
