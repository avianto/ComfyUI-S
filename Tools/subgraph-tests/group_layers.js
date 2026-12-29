// Run with run.swift in a disposable WebKit editor. A group can move without
// selecting its nodes. Check the actual layer hint, including after a second drag.
await app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled", true);
const node = (id, x, collapsed) => ({
  id, type: "EmptyLatentImage", pos: [x, 240], size: [260, 160],
  flags: { collapsed }, order: id - 1, mode: 0, inputs: [], outputs: [],
  properties: {}, widgets_values: [512, 512, 1],
});
await app.loadGraphData({
  version: 0.4, last_node_id: 3, last_link_id: 0, links: [], config: {}, extra: {},
  nodes: [node(1, 120, true), node(2, 410, false), node(3, 840, true)],
  groups: [{ id: 1, title: "Test", bounding: [100, 150, 600, 300], flags: {} }],
});
await sl(500);
const canvas = app.canvas;
canvas.ds.scale = 0.6;
canvas.ds.offset = [200, 200];
canvas.setDirty(true, true);
await sl(400);
const element = id => document.querySelector(`.lg-node[data-node-id="${id}"]`);
function check(stage, expected) {
  const actual = [1, 2, 3].filter(id => getComputedStyle(element(id)).willChange === "transform");
  if (String(actual) !== String(expected)) throw Error(`${stage}: layers [${actual}], expected [${expected}]`);
}
function pointer(type, x, y) {
  canvas.canvas.dispatchEvent(new PointerEvent(type, {
    bubbles: true, cancelable: true, clientX: x, clientY: y, pointerId: 1,
    isPrimary: true, pointerType: "mouse", button: type === "pointermove" ? -1 : 0,
    buttons: type === "pointerup" ? 0 : 1, view: window,
  }));
}
check("initial", []);
for (const dx of [72, -72]) {
  const { x, y } = element(1).getBoundingClientRect();
  const titleY = y - 45 * canvas.ds.scale;
  pointer("pointerdown", x + 24, titleY);
  for (let i = 1; i <= 6; i++) {
    pointer("pointermove", x + 24 + dx * i / 6, titleY);
    await sl(25);
    check("moving", [1, 2]);
  }
  if (Math.abs(element(1).getBoundingClientRect().x - x - dx) > 2) throw Error("Group did not move");
  pointer("pointerup", x + 24 + dx, titleY);
  await sl(350);
  check("released", [1, 2]);
}
canvas.deselectAll();
await sl(100);
check("deselected", []);
canvas.select(app.graph.getNodeById(3));
await sl(100);
check("single selection", [3]);
return "PASS group layers";
