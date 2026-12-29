// ComfyUI-S: the node behind an execution id. Nodes inside a subgraph have ids with a path ("5:12" = node 12 in the
// subgraph of node 5), which app.graph.getNodeById does not know.
import { app } from "../../scripts/app.js";

export function findNode(id) {
  if (id == null) return null;
  let graph = app.graph?.rootGraph ?? app.graph;
  let node = null;
  for (const part of String(id).split(":")) {
    node = graph?.getNodeById?.(part) ?? graph?.getNodeById?.(Number(part)) ?? null;
    if (!node) return null;
    graph = node.subgraph;
  }
  return node;
}
