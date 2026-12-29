// Run from the repo root with node Tools/storage-tests/legacy_labels.js.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
let extension;
const scope = { app: { registerExtension(e) { extension = e; } }, window: {}, console };
vm.runInNewContext(fs.readFileSync("web/subgraph_links.js", "utf8").replace(/^import .*$/m, ""), scope);

const graph = {
  nodes: [
    { type: "SDMLXLTX2Sampler", widgets_values: ["genau", "dev"] },
    { type: "CLIPTextEncode", widgets_values: ["schnell"] },
  ],
  definitions: { subgraphs: [{ nodes: [
    { type: "SDMLX_MaskCrop", widgets_values: ["nur Maske", "#ff0000"] },
    { type: "SDMLXLTX2Sampler", widgets_values: ["dev", 1, "schnell"] },
  ] }] },
};
for (let i = 0; i < 2; i++) extension.beforeConfigureGraph(graph);
assert.equal(graph.nodes[0].widgets_values[0], "precise");
assert.equal(graph.nodes[1].widgets_values[0], "schnell");
assert.equal(graph.definitions.subgraphs[0].nodes[0].widgets_values[0], "mask only");
assert.equal(graph.definitions.subgraphs[0].nodes[1].widgets_values[2], "fast");
console.log("OK legacy labels in nested graphs and unchanged prompt");

// Both the main graph and nested old graphs get the fourth output exactly once.
const legacySlots = () => [
  { name: "frames", type: "IMAGE", links: [10] },
  { name: "audio", type: "AUDIO", links: [11] },
  { name: "latent", type: "mlx_latent", links: [] },
];
const sampler = { type: "SDMLXLTX2Sampler", outputs: legacySlots() };
const other = { type: "Other", outputs: legacySlots() };
const nested = { type: sampler.type, outputs: legacySlots() };
const workflow = { nodes: [sampler, other], definitions: { subgraphs: [{ nodes: [nested] }] } };
extension.beforeConfigureGraph(workflow);
for (const node of [sampler, nested]) {
  assert.deepEqual(node.outputs.map(o => o.name), ["frames", "audio", "latent", "last_frame"]);
  assert.deepEqual(node.outputs.map(o => o.type), ["IMAGE", "AUDIO", "LATENT", "IMAGE"]);
  assert.equal(node.outputs[3].links.length, 0);
  node.outputs[3].links.push(12);
}
extension.beforeConfigureGraph(workflow);
for (const node of [sampler, nested]) {
  assert.equal(node.outputs.length, 4);
  assert.deepEqual(node.outputs.flatMap(o => o.links), [10, 11, 12]);
}
assert.equal(other.outputs.length, 3);
console.log("OK LTX last_frame and preserved links in legacy workflows");
