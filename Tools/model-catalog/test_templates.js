// Run with Tools/subgraph-tests/run.swift against a disposable server on port 8197.
// Open each bundled workflow without queuing a generation or starting a download.
const categories = await (await fetch("/templates/index.json")).json();
const templates = categories.filter(c => c.category === "SDMLX Suite").flatMap(c => c.templates);
const failures = [];
let testedDismiss = false;
const modelWidgets = ["ckpt_name", "text_encoder_name", "clip_name", "unet_name", "vae_name", "lora_name", "faceid_lora", "control_net_name", "ipadapter_name", "clip_vision_name"];
function* nodes(graph) {
  for (const n of graph._nodes ?? graph.nodes ?? []) {
    yield n;
    if (n.subgraph) yield* nodes(n.subgraph);
  }
}
for (const { name } of templates) {
  const wf = await (await fetch("/templates/" + name + ".json")).json();
  const req = wf.extra.comfyui_s;
  const ids = [...(req.models ?? []), ...(req.any ?? [])];
  const data = await (await fetch("/api/comfyswift/models?ids=" + ids.join(","))).json();
  const missing = data.items.filter(i => !i.installed && !(req.any?.includes(i.id) && data.sdxl));
  // Do not mistake model names in instructions for explicit loaders.
  const saved = [wf, ...(wf.definitions?.subgraphs ?? [])].flatMap(g => g.nodes);
  const defaults = saved.filter(n => n.type !== "Note" && Array.isArray(n.widgets_values)).flatMap(n => n.widgets_values);
  const imageWidgets = saved.filter(n => ["SDMLX_LoadImageScale", "SDMLX_SaveImage"].includes(n.type))
    .map(n => [n.id, n.type, {...n.widgets_values_named}]);
  await app.loadGraphData(wf);
  await sl(600);
  const loaded = [...nodes(app.graph.rootGraph ?? app.graph)];
  for (const [id, type, expected] of imageWidgets) {
    const node = loaded.find(n => String(n.id) === String(id) && n.type === type);
    const widget = key => node?.widgets?.find(w => w.name === key);
    if (type === "SDMLX_LoadImageScale" && !widget("Browse images")) failures.push([name, id, "image browser"]);
    for (const [key, value] of Object.entries(expected)) {
      if (key !== "upload" && widget(key)?.value !== value) failures.push([name, id, key, widget(key)?.value, value]);
    }
    if (type === "SDMLX_SaveImage" && node?.inputs[0]?.link == null) failures.push([name, id, "missing image link"]);
  }
  const values = loaded.flatMap(n => (n.widgets ?? [])
    .filter(w => modelWidgets.includes(w.name)).map(w => w.value));
  // Check the editor's own warnings as well as the final widget values.
  // The missing-model scan used to run before paths were resolved.
  const store = document.getElementById("vue-app").__vue_app__.config.globalProperties.$pinia._s.get("missingModel");
  if (!store) throw Error("Missing model store unavailable");
  for (const candidate of store.missingModelCandidates ?? []) {
    if (candidate.isMissing && modelWidgets.includes(candidate.widgetName) &&
        defaults.includes(candidate.name) && !values.includes(candidate.name)) {
      failures.push([name, "stale model warning", candidate.name]);
    }
  }
  const card = document.querySelector('[data-testid="comfyui-s-models"]');
  if (!!card !== !!missing.length) failures.push([name, "download dialog", missing.map(i => i.id)]);
  if (req.any && data.sdxl && !values.includes(data.sdxlSelection)) failures.push([name, "SDXL"]);
  if (!testedDismiss && card && !req.any && missing.length >= 2) {
    const click = label => [...card.querySelectorAll("button")].find(b => b.textContent === label)?.click();
    const snapshot = () => JSON.stringify([...nodes(app.graph.rootGraph ?? app.graph)].flatMap(n =>
      (n.widgets ?? []).filter(w => modelWidgets.includes(w.name)).map(w => w.value)));
    const before = snapshot();
    click("Dismiss");
    if (!card.isConnected || card.innerText.includes(missing[0].title) || !card.innerText.includes(missing[1].title))
      failures.push([name, "Dismiss one"]);
    click(missing.length === 2 ? "Dismiss" : "Dismiss All");
    if (card.isConnected || snapshot() !== before) failures.push([name, "Dismiss card"]);
    testedDismiss = true;
  }
  for (const i of data.items.filter(i => i.installed && i.file && i.rel)) {
    if (!defaults.some(v => typeof v === "string" && v.split("/").pop() === i.file)) continue;
    const expect = i.selection ?? (i.dir === "diffusion_models" ? "diffusion_models/" : "") + i.rel;
    if (!values.includes(expect)) failures.push([name, i.id, expect]);
  }
}
return JSON.stringify({ count: templates.length, failures });
