#!/usr/bin/env python3
"""Writes the two Ideogram 4.6 templates (UI workflows with ComfyUI core nodes) into Tools/sdmlx-templates/own:
SDMLX_Ideogram46_T2I.json (text to image) and SDMLX_Ideogram46_Edit.json (edit with a reference image + snapback).

  python3 -I Tools/ideogram4/make_templates.py
"""
import json, os, uuid

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "sdmlx-templates", "own")

UNET = "Ideogram 4.6/ideogram_4.6_int8_convrot.safetensors"
CLIP = "qwen3vl_8b_bf16.safetensors"
VAE = "flux2-vae.safetensors"
MAGIC_LORA = "Ideogram 4.6/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
# 4.6 preset V4_6_TURBO_12: 12 steps, mu 1.25, std 2.25, alpha 0.25, no CFG
SCHED = [12, 1024, 1024, 1.25, 2.25, 0.25]


class Graph:
    def __init__(self):
        self.nodes, self.links, self.next_link = [], [], 1

    def node(self, nid, type_, pos, size, widgets=None, inputs=(), outputs=(), title=None):
        n = {"id": nid, "type": type_, "pos": pos, "size": size, "flags": {}, "order": len(self.nodes), "mode": 0,
             "inputs": [{"localized_name": i[0], "name": i[0], "type": i[1], "link": None} | ({"widget": {"name": i[0]}} if len(i) > 2 and i[2] else {})
                        for i in inputs],
             "outputs": [{"localized_name": o[0], "name": o[0], "type": o[1], "links": []} for o in outputs],
             "properties": {"Node name for S&R": type_}, "widgets_values": widgets if widgets is not None else []}
        if title: n["title"] = title
        self.nodes.append(n)
        return n

    def link(self, src, out_name, dst, in_name):
        s = next(n for n in self.nodes if n["id"] == src)
        d = next(n for n in self.nodes if n["id"] == dst)
        oi = next(i for i, o in enumerate(s["outputs"]) if o["name"] == out_name)
        ii = next(i for i, x in enumerate(d["inputs"]) if x["name"] == in_name)
        lid = self.next_link
        self.next_link += 1
        s["outputs"][oi]["links"].append(lid)
        d["inputs"][ii]["link"] = lid
        self.links.append([lid, src, oi, dst, ii, s["outputs"][oi]["type"]])

    def save(self, name, group_title, bounding):
        wf = {"id": str(uuid.uuid5(uuid.NAMESPACE_URL, "comfyui-swift/" + name)), "revision": 0,
              "last_node_id": max(n["id"] for n in self.nodes), "last_link_id": self.next_link - 1,
              "nodes": self.nodes, "links": self.links,
              "groups": [{"id": 1, "title": group_title, "bounding": bounding, "color": "#3f789e", "flags": {}}],
              "config": {}, "extra": {"ds": {"scale": 0.75, "offset": [60, 420]}}, "version": 0.4}
        with open(os.path.join(out_dir, name), "w") as f:
            json.dump(wf, f, ensure_ascii=False, indent=1)
        print("written", name)


def loaders(g):
    g.node(1, "UNETLoader", [0, 0], [380, 82], [UNET, "default"], [("unet_name", "COMBO", True), ("weight_dtype", "COMBO", True)], [("MODEL", "MODEL")])
    g.node(2, "CLIPLoader", [0, 130], [380, 106], [CLIP, "ideogram4", "default"],
           [("clip_name", "COMBO", True), ("type", "COMBO", True), ("device", "COMBO", True)], [("CLIP", "CLIP")])
    g.node(3, "VAELoader", [0, 290], [380, 58], [VAE], [("vae_name", "COMBO", True)], [("VAE", "VAE")])


def magic(g, x, y, prompt, edit_image=None, size_from=None):
    """Prompt -> (Magic Prompt on/off) -> CLIPTextEncode #10. The magic prompt runs on the CLIP with its LoRA
    (LoRA Loader, strength_clip 1); the caption is encoded with the plain CLIP. Off: the prompt goes in unchanged."""
    g.node(40, "PrimitiveStringMultiline", [x, y], [420, 200], [prompt], [("value", "STRING", True)], [("STRING", "STRING")], title="Prompt")
    g.node(42, "LoraLoader", [x, y + 250], [420, 130], [MAGIC_LORA, 0.0, 1.0],
           [("model", "MODEL"), ("clip", "CLIP"), ("lora_name", "COMBO", True), ("strength_model", "FLOAT", True), ("strength_clip", "FLOAT", True)],
           [("MODEL", "MODEL"), ("CLIP", "CLIP")], title="Magic-Prompt-LoRA (nur Text-Encoder)")
    ins = [("clip", "CLIP"), ("prompt", "STRING", True), ("width", "INT"), ("height", "INT")]
    if edit_image:
        ins.append(("images.image1", "IMAGE"))
    g.node(43, "Ideogram46MagicPrompt", [x + 460, y], [380, 260], ["", 0, "fixed", 2048, 0.7, 20, 0.8],
           ins + [("seed", "INT", True), ("max_length", "INT", True), ("temperature", "FLOAT", True), ("top_k", "INT", True), ("top_p", "FLOAT", True)],
           [("caption", "STRING")])
    g.node(44, "ComfySwitchNode", [x + 460, y + 310], [380, 100], [True],
           [("on_false", "*"), ("on_true", "*"), ("switch", "BOOLEAN", True)], [("output", "*")], title="Magic Prompt an/aus")
    g.node(45, "PreviewAny", [x + 880, y], [420, 420], [], [("source", "*")], [("STRING", "STRING")], title="Prompt, der ins Bild geht")
    g.link(1, "MODEL", 42, "model")
    g.link(2, "CLIP", 42, "clip")
    g.link(42, "CLIP", 43, "clip")
    g.link(40, "STRING", 43, "prompt")
    g.link(40, "STRING", 44, "on_false")
    g.link(43, "caption", 44, "on_true")
    g.link(44, "output", 10, "text")
    g.link(44, "output", 45, "source")
    for src, out, dst_in in (size_from or []):
        g.link(src, out, 43, dst_in)
    if edit_image:
        g.link(edit_image[0], edit_image[1], 43, "images.image1")


def sampler(g, x):
    g.node(20, "RandomNoise", [x, 0], [300, 82], [42, "randomize"], [("noise_seed", "INT", True)], [("NOISE", "NOISE")])
    g.node(21, "KSamplerSelect", [x, 130], [300, 58], ["euler"], [("sampler_name", "COMBO", True)], [("SAMPLER", "SAMPLER")])
    g.node(22, "Ideogram4Scheduler", [x, 240], [300, 180], list(SCHED),
           [("steps", "INT", True), ("width", "INT", True), ("height", "INT", True), ("mu", "FLOAT", True), ("std", "FLOAT", True), ("alpha", "FLOAT", True)],
           [("SIGMAS", "SIGMAS")])
    g.node(23, "BasicGuider", [x, 470], [300, 50], [], [("model", "MODEL"), ("conditioning", "CONDITIONING")], [("GUIDER", "GUIDER")])
    g.node(24, "SamplerCustomAdvanced", [x + 340, 0], [300, 110], [],
           [("noise", "NOISE"), ("guider", "GUIDER"), ("sampler", "SAMPLER"), ("sigmas", "SIGMAS"), ("latent_image", "LATENT")],
           [("output", "LATENT"), ("denoised_output", "LATENT")])
    g.node(25, "VAEDecode", [x + 340, 160], [300, 50], [], [("samples", "LATENT"), ("vae", "VAE")], [("IMAGE", "IMAGE")])
    g.link(20, "NOISE", 24, "noise")
    g.link(21, "SAMPLER", 24, "sampler")
    g.link(22, "SIGMAS", 24, "sigmas")
    g.link(23, "GUIDER", 24, "guider")
    g.link(1, "MODEL", 23, "model")
    g.link(24, "output", 25, "samples")
    g.link(3, "VAE", 25, "vae")


NOTE_T2I = """Ideogram 4.6 [dev]: Text zu Bild (ComfyUI-Nodes wie im Original)

Dateien (models-Ordner):
  diffusion_models/Ideogram 4.6/ideogram_4.6_int8_convrot.safetensors
  text_encoders/qwen3vl_8b_bf16.safetensors (Typ ideogram4)
  loras/Ideogram 4.6/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors (Magic Prompt)
  vae/flux2-vae.safetensors

Ideogram 4.6 läuft ohne CFG mit 12 Schritten (Ideogram 4 Scheduler: mu 1.25, std 2.25, alpha 0.25). Breite und Höhe
gehen an das leere Latent und an den Scheduler (Vielfache von 16, 256…8192).

Magic Prompt (unten): schreibt aus deinem kurzen Prompt die ausführliche JSON-Beschreibung, mit der Ideogram 4.6
trainiert wurde (Qwen3-VL-8B + Magic-Prompt-LoRA, zwei Durchgänge). Mit dem Schalter „Magic Prompt an/aus“ geht
dein Prompt stattdessen unverändert ins Bild. Den fertigen Prompt zeigt „Prompt, der ins Bild geht“.
Lizenz: Ideogram 4.6 Non-Commercial (nur nicht-kommerziell)."""

NOTE_EDIT = """Ideogram 4.6 [dev]: Bild bearbeiten (Referenzbild + Snapback)

1. Bild in „Load Image“ wählen. Es wird auf etwa 1 Megapixel gebracht (Seiten Vielfache von 32).
2. Prompt: die Änderung beschreiben („Gib ihr einen roten Seidenschal“).
3. Ideogram 4.6 Snapback holt danach alle Pixel, die die Bearbeitung nicht verändert hat, aus dem Original zurück,
   damit sich das Bild bei wiederholten Bearbeitungen nicht verschiebt.

Magic Prompt (unten): schaut sich das Bild an und schreibt aus deiner Anweisung die ausführliche
JSON-Bearbeitungsanweisung, mit der Ideogram 4.6 trainiert wurde. Schalter „Magic Prompt an/aus“: aus = deine
Anweisung geht unverändert ins Modell.

Mehrere Referenzbilder: weitere VAE Encode + Set Reference Latent in die Kette hängen (das erste Bild ist das bearbeitete).
Dateien wie bei Text zu Bild. Lizenz: Ideogram 4.6 Non-Commercial."""


PROMPT_T2I = "A cozy bookshop window at dusk, a hand-lettered sign reading \"OPEN LATE\" in warm gold paint, rain on the glass, photograph"
PROMPT_MULTI = "Put the cup from image 2 into her hands, holding it in front of her chest. Keep everything else unchanged."
PROMPT_EDIT = "Give her a red silk scarf around her neck. Keep everything else unchanged."


def t2i():
    g = Graph()
    loaders(g)
    g.node(10, "CLIPTextEncode", [420, 0], [420, 200], [""], [("clip", "CLIP"), ("text", "STRING", True)], [("CONDITIONING", "CONDITIONING")])
    g.node(11, "PrimitiveInt", [420, 250], [300, 82], [1024, "fixed"], [("value", "INT", True)], [("INT", "INT")], title="Breite")
    g.node(12, "PrimitiveInt", [420, 370], [300, 82], [1024, "fixed"], [("value", "INT", True)], [("INT", "INT")], title="Höhe")
    g.node(13, "EmptyFlux2LatentImage", [420, 490], [300, 106], [1024, 1024, 1],
           [("width", "INT", True), ("height", "INT", True), ("batch_size", "INT", True)], [("LATENT", "LATENT")])
    sampler(g, 880)
    g.node(30, "SaveImage", [1560, 0], [520, 560], ["Ideogram46"], [("images", "IMAGE"), ("filename_prefix", "STRING", True)], [])
    g.node(1001, "Note", [0, -300], [840, 260], [NOTE_T2I], [], [])
    g.link(2, "CLIP", 10, "clip")
    g.link(10, "CONDITIONING", 23, "conditioning")
    for src, dst_in in [(11, "width"), (12, "height")]:
        g.link(src, "INT", 13, dst_in)
        g.link(src, "INT", 22, dst_in)
    g.link(13, "LATENT", 24, "latent_image")
    g.link(25, "IMAGE", 30, "images")
    magic(g, 0, 700, PROMPT_T2I, size_from=[(11, "INT", "width"), (12, "INT", "height")])
    g.save("SDMLX_Ideogram46_T2I.json", "Ideogram 4.6: Text zu Bild", [-20, -340, 2140, 1500])


def edit():
    g = Graph()
    loaders(g)
    g.node(4, "LoadImage", [0, 400], [380, 420], ["woman.png", "image"], [("image", "COMBO", True), ("upload", "IMAGEUPLOAD", True)],
           [("IMAGE", "IMAGE"), ("MASK", "MASK")])
    g.node(5, "ImageScaleToTotalPixels", [420, 400], [300, 106], ["lanczos", 1.0, 32],
           [("image", "IMAGE"), ("upscale_method", "COMBO", True), ("megapixels", "FLOAT", True), ("resolution_steps", "INT", True)], [("IMAGE", "IMAGE")])
    g.node(6, "GetImageSize", [420, 550], [300, 90], [], [("image", "IMAGE")], [("width", "INT"), ("height", "INT"), ("batch_size", "INT")])
    g.node(7, "VAEEncode", [420, 690], [300, 50], [], [("pixels", "IMAGE"), ("vae", "VAE")], [("LATENT", "LATENT")])
    g.node(10, "CLIPTextEncode", [420, 0], [420, 200], [""], [("clip", "CLIP"), ("text", "STRING", True)], [("CONDITIONING", "CONDITIONING")])
    g.node(14, "ReferenceLatent", [420, 250], [300, 50], [], [("conditioning", "CONDITIONING"), ("latent", "LATENT")], [("CONDITIONING", "CONDITIONING")])
    g.node(13, "EmptyFlux2LatentImage", [760, 550], [300, 106], [1024, 1024, 1],
           [("width", "INT", True), ("height", "INT", True), ("batch_size", "INT", True)], [("LATENT", "LATENT")])
    sampler(g, 1100)
    g.node(26, "Ideogram46Snapback", [1440, 260], [300, 150], [15.0, 8.0, 60.0, True],
           [("image", "IMAGE"), ("reference", "IMAGE"), ("mask", "MASK"), ("change_threshold", "FLOAT", True), ("blur", "FLOAT", True),
            ("feather", "FLOAT", True), ("shade_match", "BOOLEAN", True)], [("IMAGE", "IMAGE")])
    g.node(30, "SaveImage", [1780, 0], [520, 560], ["Ideogram46_Edit"], [("images", "IMAGE"), ("filename_prefix", "STRING", True)], [])
    g.node(1001, "Note", [0, -300], [840, 260], [NOTE_EDIT], [], [])
    g.link(2, "CLIP", 10, "clip")
    g.link(4, "IMAGE", 5, "image")
    g.link(5, "IMAGE", 6, "image")
    g.link(5, "IMAGE", 7, "pixels")
    g.link(3, "VAE", 7, "vae")
    g.link(10, "CONDITIONING", 14, "conditioning")
    g.link(7, "LATENT", 14, "latent")
    g.link(14, "CONDITIONING", 23, "conditioning")
    for out, dst_in in [("width", "width"), ("height", "height")]:
        g.link(6, out, 13, dst_in)
        g.link(6, out, 22, dst_in)
    g.link(13, "LATENT", 24, "latent_image")
    g.link(25, "IMAGE", 26, "image")
    g.link(5, "IMAGE", 26, "reference")
    g.link(26, "IMAGE", 30, "images")
    magic(g, 0, 900, PROMPT_EDIT, edit_image=(5, "IMAGE"))
    g.save("SDMLX_Ideogram46_Edit.json", "Ideogram 4.6: Bild bearbeiten", [-20, -340, 2360, 1700])


NOTE_MULTI = """Ideogram 4.6 [dev]: Bearbeiten mit mehreren Referenzbildern

Bild 1 ist das Bild, das bearbeitet wird; Bild 2 (und weitere) liefern Dinge, Personen oder Stil.
Im Prompt heißen sie „image 1“, „image 2“ … („Put the cup from image 2 into her hands“).
Weitere Bilder: Load Image + Scale an „Set Reference Multi Latent“ (neuer Eingang erscheint automatisch) UND in
der gleichen Reihenfolge an „Ideogram 4.6 Magic Prompt“ hängen.
Nummern der Eingänge: „Set Reference Multi Latent“ beginnt bei image0, „Magic Prompt“ bei image1. Es zählt nur die
Reihenfolge von oben nach unten: image0 bzw. image1 ist Bild 1, der nächste Eingang Bild 2 usw.
Das Ergebnis hat die Größe von Bild 1 (ca. 1 Megapixel); Snapback holt Unverändertes aus Bild 1 zurück.
Magic Prompt (unten) schaut sich alle Bilder an; Schalter „Magic Prompt an/aus“.
Dateien wie bei Text zu Bild. Lizenz: Ideogram 4.6 Non-Commercial."""


def multi():
    g = Graph()
    loaders(g)
    for nid, img, y in [(4, "woman.png", 400), (8, "cup.png", 900)]:
        g.node(nid, "LoadImage", [0, y], [380, 420], [img, "image"], [("image", "COMBO", True), ("upload", "IMAGEUPLOAD", True)],
               [("IMAGE", "IMAGE"), ("MASK", "MASK")], title="Bild 1 (wird bearbeitet)" if nid == 4 else "Bild 2")
        g.node(nid + 1, "ImageScaleToTotalPixels", [420, y], [300, 106], ["lanczos", 1.0, 32],
               [("image", "IMAGE"), ("upscale_method", "COMBO", True), ("megapixels", "FLOAT", True), ("resolution_steps", "INT", True)], [("IMAGE", "IMAGE")])
        g.link(nid, "IMAGE", nid + 1, "image")
    g.node(6, "GetImageSize", [420, 550], [300, 90], [], [("image", "IMAGE")], [("width", "INT"), ("height", "INT"), ("batch_size", "INT")])
    g.node(10, "CLIPTextEncode", [420, 0], [420, 200], [""], [("clip", "CLIP"), ("text", "STRING", True)], [("CONDITIONING", "CONDITIONING")])
    g.node(14, "ReferenceMultiLatent", [760, 250], [320, 150], ["keep resolution"],
           [("positive", "CONDITIONING"), ("negative", "CONDITIONING"), ("vae", "VAE"), ("images.image0", "IMAGE"), ("images.image1", "IMAGE"),
            ("resolution", "COMFY_DYNAMICCOMBO_V3", True)],
           [("positive", "CONDITIONING"), ("negative", "CONDITIONING"), ("empty_latent", "LATENT")])
    sampler(g, 1100)
    g.node(26, "Ideogram46Snapback", [1440, 260], [300, 150], [15.0, 8.0, 60.0, True],
           [("image", "IMAGE"), ("reference", "IMAGE"), ("mask", "MASK"), ("change_threshold", "FLOAT", True), ("blur", "FLOAT", True),
            ("feather", "FLOAT", True), ("shade_match", "BOOLEAN", True)], [("IMAGE", "IMAGE")])
    g.node(30, "SaveImage", [1780, 0], [520, 560], ["Ideogram46_EditMulti"], [("images", "IMAGE"), ("filename_prefix", "STRING", True)], [])
    g.node(1001, "Note", [0, -300], [840, 260], [NOTE_MULTI], [], [])
    g.link(2, "CLIP", 10, "clip")
    g.link(5, "IMAGE", 6, "image")
    g.link(10, "CONDITIONING", 14, "positive")
    g.link(3, "VAE", 14, "vae")
    g.link(5, "IMAGE", 14, "images.image0")
    g.link(9, "IMAGE", 14, "images.image1")
    g.link(14, "positive", 23, "conditioning")
    g.link(14, "empty_latent", 24, "latent_image")
    for out in ["width", "height"]:
        g.link(6, out, 22, out)
    g.link(25, "IMAGE", 26, "image")
    g.link(5, "IMAGE", 26, "reference")
    g.link(26, "IMAGE", 30, "images")
    magic(g, 0, 1400, PROMPT_MULTI, edit_image=(5, "IMAGE"))
    n43 = next(n for n in g.nodes if n["id"] == 43)
    n43["inputs"].insert(5, {"localized_name": "images.image2", "name": "images.image2", "type": "IMAGE", "link": None})
    g.link(9, "IMAGE", 43, "images.image2")
    g.save("SDMLX_Ideogram46_EditMulti.json", "Ideogram 4.6: mehrere Referenzbilder", [-20, -340, 2360, 2200])


t2i()
edit()
multi()
