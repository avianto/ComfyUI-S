// Run with run.swift in a disposable editor with input/Notes/example.txt containing "test prompt".
const {openImageBrowser} = await import('/extensions/sdmlx/js/sdmlx_image_browser.js')
const {openPromptBrowser} = await import('/extensions/sdmlx/js/sdmlx_prompt_browser.js')
const check = (v, msg) => { if (!v) throw Error(msg) }
const find = async (fn, msg) => {
  for (let i = 0; i < 80; i++) { const item = fn(); if (item) return item; await sl(50) }
  throw Error(msg)
}
const tabs = dialog => [...dialog.querySelectorAll('.sdmlx-tabs button')]
const verify = (dialog, current) => {
  const buttons = tabs(dialog)
  check(buttons.map(b => b.textContent).join(',') === 'Input,Output', 'Unexpected sources')
  check(buttons.find(b => b.getAttribute('aria-pressed') === 'true')?.textContent === current, 'Unexpected source')
}
const node = {widgets:[{name:'prompt', value:1}, {name:'prompt_1', value:''}],
  properties:{sdmlx_prompt_browser_folder:{library:'prompts'}}}
let dialog = openImageBrowser({widgets:[{name:'image',value:''}]})
try {
  verify(dialog, 'Input')
  dialog.close()
  dialog = openPromptBrowser(node)
  verify(dialog, 'Input')
  const folder = await find(() => dialog.querySelector('.sdmlx-folder[title="Notes"]'), 'Missing Notes')
  folder.click()
  const file = await find(() => [...dialog.querySelectorAll('.sdmlx-image')].find(el => el.textContent.includes('example.txt')), 'Missing prompt')
  file.click()
  await find(() => !dialog.open, 'Prompt not loaded')
  check(node.widgets[1].value.trim() === 'test prompt', 'Wrong prompt')
  dialog = openPromptBrowser(node)
  verify(dialog, 'Input')
  await find(() => dialog.querySelector('.sdmlx-current')?.textContent.includes('example.txt'), 'Subfolder or selected prompt not remembered')
  tabs(dialog)[1].click()
  verify(dialog, 'Output')
  return 'PASS image and prompt sources, legacy tab, prompt import and subfolders'
} finally { dialog.close() }
