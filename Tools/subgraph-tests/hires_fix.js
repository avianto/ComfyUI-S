// WebKit test. Run through hires_fix.py with the bundled editor.
const release = "SDMLX_HiresFix", lab = release + "Lab";
const check = (ok, message) => { if (!ok) throw Error(message); };
const visible = n => n.widgets.filter(w => n.isWidgetVisible(w)).map(w => w.name);
const widget = (n, name) => n.widgets.find(w => w.name === name);
async function set(n, name, value) {
  const w = widget(n, name);
  w.value = value;
  w.callback?.call(w, value);
  await sl(90);
}
function add(type) {
  const n = LiteGraph.createNode(type);
  app.graph.add(n);
  return n;
}
async function load(graph) {
  app.graph.clear();
  await app.loadGraphData(structuredClone(graph));
  await sl(180);
  return app.graph.nodes.find(n => n.type === lab || n.type === release);
}

app.graph.clear();
const n = add(release), zoo = add("SDMLX_SamplerZoo"), image = add("LoadImage");
await sl(220);
check(visible(n).join() === "scale_factor,denoise,seed,control_after_generate,steps,cfg,sampler_name,scheduler,preview", "compact view");
check(n.size[1] === n.computeSize()[1], "extra blank rows");
check(!widget(n, "krea2_mode"), "release has Turbo");
n.toggleAdvanced();
await sl(100);
check(visible(n).length === 14, "advanced view");
await set(n, "custom_size", true);
await set(n, "decode_mode", "tiled");
n.toggleAdvanced();
await sl(130);
check(!visible(n).includes("scale_factor") && visible(n).includes("custom_width") && visible(n).includes("decode_overlap"), "active options");
image.connect(1, n, n.findInputSlot("denoise_mask"));
zoo.connect(0, n, n.findInputSlot("sampler_zoo"));
await sl(150);
check(visible(n).includes("detail_steps") && widget(n, "scheduler").disabled, "linked controls");

// Reconstruct the old slot layout including both external sockets and the Spectrum widget.
const saved = JSON.parse(JSON.stringify(app.graph.serialize()));
const copy = saved.nodes.find(x => x.type === release);
copy.inputs.splice(5, 0, {name: "speed_patch_input"}, {name: "spectrum_acceleration_advanced"});
copy.inputs.splice(23, 0, {name: "spectrum_acceleration", widget: {name: "spectrum_acceleration"}});
copy.inputs.push({name: "krea2_mode", type: "COMBO", widget: {name: "krea2_mode"}, link: null});
copy.widgets_values.splice(15, 0, "auto");
copy.widgets_values[23] = 7;
for (const link of saved.links) link[4] += 2;
for (const [mode, expected] of [["Turbo Adaptive", "Turbo Adaptive"], ["Standard", null], [true, "Turbo Fixed"], [false, null]]) {
  copy.widgets_values[24] = mode;
  copy.inputs.at(-1).name = copy.inputs.at(-1).widget.name = typeof mode === "boolean" ? "krea2_turbo_fixed_steps" : "krea2_mode";
  let m = await load(saved);
  for (let i = 0; i < 2; i++) {
    const prompt = (await app.graphToPrompt()).output[m.id];
    const args = prompt.inputs;
    check(prompt.class_type === (expected ? lab : release) && (args.krea2_mode ?? null) === expected, "mode " + mode);
    check(args.sampler_zoo?.join() === "2,0" && args.denoise_mask?.join() === "3,1", "links");
    check(args.detail_steps === 7 && args.decode_mode === "tiled" && args.preview === false, "widget positions");
    if (i === 0) m = await load(JSON.parse(JSON.stringify(app.graph.serialize())));
  }
}
for (const template of templates) {
  const m = await load(template);
  const args = (await app.graphToPrompt()).output[m.id].inputs;
  check(m.type === release && args.image && args.decode_mode === "auto" && args.decode_tile_size === 1024, "template");
  check(visible(m).includes("patch_strength") === (args.speed_patch !== "None"), "patch controls");
}
app.graph.clear();
const loader = add("SDMLX_CheckpointLoader"), experiment = add(lab);
loader.connect(0, experiment, experiment.findInputSlot("mlx_model"));
await set(loader, "ckpt_name", "renamed.safetensors");
check(!visible(experiment).includes("krea2_mode"), "SDXL mode");
await set(loader, "ckpt_name", "diffusion_models/other.safetensors");
check(visible(experiment).includes("krea2_mode"), "Krea 2 mode");
await set(experiment, "krea2_mode", "Turbo Fixed");
check(widget(experiment, "steps").disabled && widget(experiment, "steps").label.includes("auto"), "fixed steps");
check(widget(experiment, "sampler_name").label.includes("Euler"), "fixed sampler");
await set(experiment, "krea2_mode", "Turbo Adaptive");
check(!widget(experiment, "steps").disabled, "adaptive steps");
await set(loader, "ckpt_name", "renamed.safetensors");
check(!widget(experiment, "steps").disabled, "SDXL steps");
return "Hires Fix editor passed";
