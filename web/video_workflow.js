// The bundled editor reads the first 64 MiB of an MP4. AVAssetWriter puts moov
// after the frames. Skip media payloads and feed the same parser just the udta box.
import { app } from "../../scripts/app.js";

const limit = 64 * 1024 * 1024;

async function findBox(file, type) {
  let offset = 0;
  for (let count = 0; count < 256 && offset + 8 <= file.size; count++) {
    const view = new DataView(await file.slice(offset, offset + 16).arrayBuffer());
    const extended = view.getUint32(0) === 1;
    if (extended && view.byteLength < 16) return;
    const size = extended ? Number(view.getBigUint64(8)) : view.getUint32(0) || file.size - offset;
    const header = extended ? 16 : 8;
    if (!Number.isSafeInteger(size) || size < header || size > file.size - offset) return;
    if (view.getUint32(4) === type) return file.slice(offset + header, offset + size);
    offset += size;
  }
}

async function workflowFile(file) {
  const movie = await findBox(file, 0x6d6f6f76); // moov
  const data = await findBox(movie ?? file, 0x75647461); // udta
  if (!data || data.size + 8 > limit) return;
  const header = new DataView(new ArrayBuffer(8));
  header.setUint32(0, data.size + 8);
  header.setUint32(4, 0x75647461);
  const tags = await window.comfyAPI.isobmff.getFromIsobmffFile(new Blob([header, data]));
  const graph = tags?.workflow ?? tags?.prompt;
  if (!graph || typeof graph !== "object") return;
  return new File([JSON.stringify(graph)], file.name.replace(/\.mp4$/i, "") + ".json", { type: "application/json" });
}

app.registerExtension({
  name: "comfyswift.videoWorkflow",
  setup() {
    const handle = app.handleFile;
    app.handleFile = async function (file, ...args) {
      if (file?.size > limit && (file.type === "video/mp4" || /\.mp4$/i.test(file.name))) {
        try {
          file = (await workflowFile(file)) ?? file;
        } catch {
          // Unrecognized videos follow the editor's normal import path.
        }
      }
      return handle.call(this, file, ...args);
    };
  },
});
