await app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled", true);
await sl(500);
app.graph.clear();
function add(type, x, y, settings = {}) {
  const node = LiteGraph.createNode(type);
  node.pos = [x, y];
  app.graph.add(node);
  for (const [k,v] of Object.entries(settings)) node.widgets.find(w => w.name === k).value = v;
  return node;
}
const a = add("SDMLX_LoadImageScale", 30, 50, {image:"source.png",original_size:true});
const b = add("EmptyImage", 30, 450, {width:128, height:96, color:0x1060dc});
const compare = ["ImageCompare","Image Comparer (rgthree)"].map((type, i) => {
  const n = add(type, 410 + 380*i, 150);
  a.connect(0, n, n.findInputSlot("image_a"));
  b.connect(0, n, n.findInputSlot("image_b"));
  n.setSize([350,350]);
  return n;
});
app.canvas.ds.scale = 1;
app.canvas.ds.offset = [0,0];
await sl(500);
const result = [];
function preview(filename) { return {images:[{filename,type:"input",subfolder:""}]}; }
// rgthree can serialize the last output into the widget. Resubmit the identical
// prompt for the cache case instead of exporting the graph again.
const firstGraph = (await app.graphToPrompt()).output;
for (const run of ["first", "cached", "changed"]) {
  if (run === "changed") b.widgets.find(w => w.name === "color").value = 0x204030;
  const graph = run === "changed" ? (await app.graphToPrompt()).output : firstGraph;
  const res = await fetch("/api/prompt", {method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({prompt:graph})});
  if (!res.ok) throw Error(await res.text());
  const {prompt_id:id} = await res.json();
  let history;
  for (let i=0; i<80 && !history; ++i) {
    await sl(100);
    history = (await (await fetch("/api/history/"+id)).json())[id];
  }
  if (history?.status?.status_str !== "success") throw Error(JSON.stringify(history?.status));
  // A loader and a detailer can have their own previews unrelated to the wired IMAGE slots.
  app.nodeOutputs = {...history.outputs, [a.id]:preview("mask.png"), [b.id]:preview("crop.png")};
  if (run === "changed") {
    await sl(300);
    app.nodeOutputs = {...history.outputs, [a.id]:preview("crop.png"), [b.id]:preview("mask.png")};
  }
  await sl(650);
  for (const n of compare) {
    const ui = history.outputs[n.id];
    const images = [...document.querySelectorAll('[data-node-id="'+n.id+'"] [data-testid="image-compare-viewport"] img')];
    images.sort((l,r) => Number(!!r.style.clipPath) - Number(!!l.style.clipPath));
    const ctx = document.createElement('canvas').getContext('2d');
    const pixels = [];
    for (const img of images) {
      await img.decode();
      ctx.clearRect(0,0,1,1);
      ctx.drawImage(img,0,0);
      pixels.push([...ctx.getImageData(0,0,1,1).data]);
    }
    result.push({run,type:n.type, expected:[ui.a_images[0].filename,ui.b_images[0].filename],
      actual:images.map(img=>new URL(img.src).searchParams.get("filename")), pixels});
  }
}
return JSON.stringify(result);
