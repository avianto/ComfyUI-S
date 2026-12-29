// ComfyUI-S: pulling a cable out of a node with growing inputs (Ideogram 4.6 Magic Prompt, Set Reference Multi Latent:
// image0, image1, image2 …) leaves the other cables where they are.
//
// The editor closes the gap by moving all later cables one input up. Whoever pulls out the first picture to plug in
// another one finds the second picture's cable on that input by then, and the new cable throws it out. So the gap stays
// while a later input of the group is still in use; the nodes skip empty inputs. Pulling out the last cable still
// removes the spare inputs behind it.
import { app } from "../../scripts/app.js";

const INPUT = 1; // LiteGraph.INPUT

function leavesGap(node, slot) {
  const groups = node.comfyDynamic?.autogrow;
  const name = node.inputs?.[slot]?.name;
  if (!groups || !name) return false;
  const group = Object.keys(groups).find((g) => name.startsWith(`${g}.`));
  // groups with several inputs per step stay as the editor has them
  if (!group || groups[group].inputSpecs?.length !== 1) return false;
  return node.inputs.some((i, k) => k > slot && i.link != null && i.name.startsWith(`${group}.`));
}

app.registerExtension({
  name: "comfyswift.growingInputs",
  nodeCreated(node) {
    if (!node.comfyDynamic?.autogrow) return;
    const changed = node.onConnectionsChange;
    node.onConnectionsChange = function (type, slot, connected, ...rest) {
      const dynamic = this.comfyDynamic;
      if (type !== INPUT || connected || !leavesGap(this, slot)) return changed?.call(this, type, slot, connected, ...rest);
      // without its groups the editor's own handler does nothing; everyone else's still runs
      const groups = dynamic.autogrow;
      dynamic.autogrow = {};
      try { return changed?.call(this, type, slot, connected, ...rest); } finally { dynamic.autogrow = groups; }
    };
  },
});
