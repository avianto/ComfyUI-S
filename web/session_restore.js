// ComfyUI-S: keeps the open workflow tabs across app restarts and updates. The editor remembers its tabs and
// their unsaved state in browser storage (localStorage "Comfy.Workflow.*"), which the app's web view keeps only in
// memory. Every few seconds those entries are copied to the server (user data
// comfyswift/storage.json); the app puts them back before the editor starts when they are missing.
import { api } from "../../scripts/api.js";

const FILE = "comfyswift%2Fstorage.json";
let last = "";

function collect() {
  const out = {};
  for (let i = 0; i < localStorage.length; i++) {
    const k = localStorage.key(i);
    if (k && (k === "comfyswift.maskPalette" || k.startsWith("Comfy.Workflow.") || k.startsWith("Comfy.OpenWorkflowsPaths") || k.startsWith("Comfy.ActiveWorkflowIndex"))) {
      out[k] = localStorage.getItem(k);
    }
  }
  return out;
}

let pending = Promise.resolve(true);
function save() {
  pending = pending.then(write, write);
  return pending;
}

async function write() {
  const data = collect();
  const text = JSON.stringify(data);
  if (text === last || Object.keys(data).length === 0) return true;
  try {
    const response = await api.fetchApi(`/userdata/${FILE}?overwrite=true`, { method: "POST", body: text, headers: { "Content-Type": "application/json" } });
    if (!response.ok) return false;
    last = text;
    return true;
  } catch (e) { console.warn("ComfyUI-S session save", e); return false; }
}

setTimeout(() => { save(); setInterval(save, 3000); }, 5000);
// The app calls this when it quits, so the last changes are not lost.
window.comfyswiftSaveSession = save;
window.addEventListener("pagehide", () => { save(); });
