// dispatch a file drop onto a fresh canvas, through the shipped editor's normal handler
const fileData = await (await fetch("/api/view?" + new URLSearchParams(descriptor))).blob();
let movie = fileData;
if (large) {
  // A free box before the trailing moov moves metadata past the editor's 64 MiB limit.
  const bytes = new Uint8Array(await fileData.arrayBuffer());
  const pos = new TextDecoder("latin1").decode(bytes).lastIndexOf("moov") - 4;
  if (pos < 0) throw Error("missing movie");
  const free = new Uint8Array(65 * 1024 * 1024);
  new DataView(free.buffer).setUint32(0, free.length);
  free.set([102, 114, 101, 101], 4);
  movie = new Blob([fileData.slice(0, pos), free, fileData.slice(pos)]);
}
const dt = new DataTransfer();
dt.items.add(new File([movie], large ? "large.mp4" : descriptor.filename, { type: "video/mp4" }));
app.graph.clear();
const canvas = app.canvas.canvas;
const rect = canvas.getBoundingClientRect();
const drop = new DragEvent("drop", { bubbles:true, cancelable:true, dataTransfer:dt,
  clientX:rect.left + 10, clientY:rect.top + 10 });
canvas.dispatchEvent(drop);
for (let i=0; i<80 && !app.graph._nodes.length; i++) await sl(100);
await sl(500);
return JSON.stringify({size:movie.size, prevented:drop.defaultPrevented, nodes:app.graph.serialize().nodes,
  links:app.graph.serialize().links});
