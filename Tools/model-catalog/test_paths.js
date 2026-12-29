// Run through test_paths.py against a disposable server.
const rows = [
  ["SDMLX_CheckpointLoader", "ckpt_name", "old/Fox.safetensors", "new/deep/Fox.safetensors"],
  ["SDMLX_CheckpointLoader", "ckpt_name", "diffusion_models\\old\\Video.safetensors", "diffusion_models/LTX2.3/Video.safetensors"],
  ["CheckpointLoaderSimple", "ckpt_name", "two/twin.safetensors", "two/twin.safetensors"],
  ["CheckpointLoaderSimple", "ckpt_name", "old/twin.safetensors", "old/twin.safetensors"],
  ["SDMLX_CLIPLoader", "text_encoder_name", "old/X.safetensors", "encoders/X.safetensors"],
  ["SDMLX_VAELoader", "vae_name", "Fox.safetensors", "first/Fox.safetensors"],
  ["SDMLX_MultiLoraLoader", "lora_1", "old/Fox.safetensors", "styles/Fox.safetensors"],
  ["SDMLX_LoraLoader", "lora_name", "old/Grey.safetensors", "styles/Grey.safetensors"],
  ["PrimitiveString", "value", "old/Fox.safetensors", "old/Fox.safetensors"]
];
app.graph.clear();
for (const [type,key,value] of rows) {
  const node = LiteGraph.createNode(type);
  app.graph.add(node);
  node.widgets.find(w => w.name === key).value = value;
}
const wf = app.graph.serialize();
await app.loadGraphData(wf);
await sl(500);
const nodes = (app.graph.rootGraph ?? app.graph)._nodes;
const errors = [];
for (const [i,[type,key,,want]] of rows.entries()) {
  const node = nodes[i];
  const value = node.widgets.find(w => w.name === key)?.value;
  if (value !== want) errors.push({ type, key, value, want });
}
if (errors.length) return JSON.stringify(errors);
const saved = app.graph.serialize();
if (!JSON.stringify(saved.nodes[0].widgets_values).includes(rows[0][3])) return "Saved path is stale";
return "PASS relocated models in WebKit";
