#!/usr/bin/env python3
"""Writes the MiniMax H3 Image template (UI workflow with ComfyUI core nodes) into Tools/sdmlx-templates/own.

  python3 -I Tools/minimax-h3/make_template.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ideogram4"))
from make_templates import Graph

NOTE = """MiniMax H3 Image: Text zu Bild (ComfyUI-Nodes wie im Original)

Dateien (models-Ordner):
  diffusion_models/MiniMax H3/minimax_h3_image_pruned_int8_convrot.safetensors (21 GB)
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors (27 GB, Typ minimax)
  vae/minimax_h3_image_vae_fp16.safetensors (1,2 GB)

6 Schritte, CFG 1, euler, simple: dafür ist das Modell gemacht, bitte so lassen. Es ist auf etwa 2048 × 2048 Pixel
und mehr ausgelegt, Breite und Höhe müssen durch 32 teilbar sein (0 = 2048).
Text-Encoder und Bildmodell werden Block für Block von der Platte gelesen und belegen deshalb wenig Arbeitsspeicher.
Bearbeiten mit Referenzbildern gibt es in der Swift-Version noch nicht."""
PROMPT = "A cozy bookshop window at dusk, a hand-lettered sign reading \"OPEN LATE\" in warm gold paint, photograph"

g = Graph()
g.node(1, "UNETLoader", [0, 0], [420, 82], ["MiniMax H3/minimax_h3_image_pruned_int8_convrot.safetensors", "default"],
       [("unet_name", "COMBO", True), ("weight_dtype", "COMBO", True)], [("MODEL", "MODEL")])
g.node(2, "CLIPLoader", [0, 130], [420, 106], ["qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "minimax", "default"],
       [("clip_name", "COMBO", True), ("type", "COMBO", True), ("device", "COMBO", True)], [("CLIP", "CLIP")])
g.node(3, "VAELoader", [0, 290], [420, 58], ["minimax_h3_image_vae_fp16.safetensors"], [("vae_name", "COMBO", True)], [("VAE", "VAE")])
g.node(10, "MiniMaxH3ImageConditioning", [460, 0], [460, 340], [PROMPT, 2048, 2048],
       [("clip", "CLIP"), ("vae", "VAE"), ("images.image_0", "IMAGE"), ("prompt", "STRING", True), ("width", "INT", True), ("height", "INT", True)],
       [("positive", "CONDITIONING"), ("LATENT", "LATENT")])
g.node(11, "ConditioningZeroOut", [460, 390], [300, 30], [], [("conditioning", "CONDITIONING")], [("CONDITIONING", "CONDITIONING")])
g.node(20, "KSampler", [960, 0], [320, 262], [42, "randomize", 6, 1.0, "euler", "simple", 1.0],
       [("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"), ("latent_image", "LATENT"), ("seed", "INT", True), ("steps", "INT", True),
        ("cfg", "FLOAT", True), ("sampler_name", "COMBO", True), ("scheduler", "COMBO", True), ("denoise", "FLOAT", True)], [("LATENT", "LATENT")])
g.node(21, "VAEDecode", [960, 310], [320, 50], [], [("samples", "LATENT"), ("vae", "VAE")], [("IMAGE", "IMAGE")])
g.node(30, "SaveImage", [1320, 0], [560, 600], ["MiniMaxH3"], [("images", "IMAGE"), ("filename_prefix", "STRING", True)], [])
g.node(1001, "Note", [0, -300], [920, 260], [NOTE], [], [])
for link in [(2, "CLIP", 10, "clip"), (10, "positive", 20, "positive"), (10, "positive", 11, "conditioning"), (11, "CONDITIONING", 20, "negative"),
             (10, "LATENT", 20, "latent_image"), (1, "MODEL", 20, "model"), (20, "LATENT", 21, "samples"), (3, "VAE", 21, "vae"), (21, "IMAGE", 30, "images")]:
    g.link(*link)
g.save("SDMLX_MiniMaxH3_T2I.json", "MiniMax H3 Image: Text zu Bild", [-20, -340, 1920, 980])
