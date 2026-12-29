# Small random-weight MiniMax H3 Image parts and their reference results, computed on the CPU with ComfyUI's own classes
# (DiT, VAE decoder) and a transcription of the Qwen3 text layers. INT8 weights are stored in ComfyUI's ConvRot form.
#   cd <ComfyUI> && python Tools/minimax-h3/make_ref.py <output folder>
import sys, os, json, math
out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True)
sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F
from safetensors.torch import save_file
import comfy.options; comfy.options.enable_args_parsing()
import comfy.ops
from comfy.ldm.minimax.model import MiniMaxH3ImageModel
torch.set_grad_enabled(False)
torch.manual_seed(0); torch.set_grad_enabled(False)
H4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
H = torch.kron(torch.kron(H4, H4), torch.kron(H4, H4)) / 16
def quant(w):  # effective weight = scale * q * H^T in blocks of 256
    r = (w.reshape(-1, 256) @ H).reshape(w.shape); s = r.abs().amax(1, keepdim=True) / 127
    q = torch.round(r / s).clamp(-127, 127)
    return q.to(torch.int8), s, ((q * s).reshape(-1, 256) @ H.T).reshape(w.shape)
DESC = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode()), dtype=torch.uint8)
def store(sd, names):
    file, exact = {}, {}
    for k, v in sd.items():
        if k in names:
            q, s, e = quant(v); file[k] = q; file[k[:-7] + ".weight_scale"] = s; file[k[:-7] + ".comfy_quant"] = DESC.clone(); exact[k] = e
        else: file[k] = v; exact[k] = v
    return file, exact

# DiT: 3 blocks, width 512
grid = [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0]
m = MiniMaxH3ImageModel(pdd_sigmas=grid, pdd_steps=6, hidden_size=512, num_layers=3, token_refiner_num_layers=2, num_attention_heads=4, attention_head_dim=128,
                        ffn_hidden_size=768, text_dim=256, latents_dim=24, adaln_curve_grid=65, time_embed_dim=8, dtype=torch.float32, device="cpu", operations=comfy.ops.disable_weight_init)
sd = {}
for k, v in m.state_dict().items():
    if k == "rope.inv_freq": sd[k] = 1.0 / (10000.0 ** (torch.arange(16, dtype=torch.float32) / 16)) if not torch.isfinite(v).all() or v.abs().sum() == 0 else v.float()
    elif "norm" in k: sd[k] = 1 + 0.1 * torch.randn(v.shape)
    elif k == "adaln_t_table": sd[k] = torch.cumsum(torch.randn(v.shape) * 0.1, 0)
    elif k.endswith("bias"): sd[k] = 0.02 * torch.randn(v.shape)
    else: sd[k] = torch.randn(v.shape) * (0.3 if "adaln" in k else 0.03)
    if sd[k].dtype == torch.float32 and not ("video_" in k or k in ("adaln_t_table", "rope.inv_freq")): sd[k] = sd[k].to(torch.bfloat16).float()
names = [k for k in sd if k.startswith("blocks.") and k.endswith(".weight") and any(s in k for s in ("qkv_proj", "out_proj", "fc1", "fc2"))]
file, exact = store(sd, names)
m.load_state_dict(exact, strict=True); m.requires_grad_(False)
keep = lambda k: "video_" in k or k in ("adaln_t_table", "rope.inv_freq") or k.endswith("weight_scale")
save_file({k: (v if v.dtype != torch.float32 or keep(k) else v.to(torch.bfloat16)).contiguous() for k, v in file.items()}, out + "/dit.safetensors",
          metadata={"config": json.dumps({"transformer": {"pdd_steps": 6, "pdd_sigmas": grid}})})
ref = {"latent": torch.randn(1, 24, 8, 12), "context": torch.randn(1, 40, 256)}
for name, sigmas, i in (("first", grid, 0), ("third", grid, 2), ("last", grid, 5), ("wide", [1.0, 0.75, 0.0], 1)):
    s = torch.tensor(sigmas)
    ref["out_" + name] = m(ref["latent"][:, :, None], s[i:i + 1] * 1000, ref["context"], transformer_options={"sample_sigmas": s})[:, :, 0].contiguous()

# Refiner-only adapter. Compare runtime LoRA with the equivalent dense update in ComfyUI.
# Use both naming schemes and a private generator to leave the remaining fixtures unchanged.
gen = torch.Generator().manual_seed(42)
adapter = {}
for name in ("token_refiner.blocks.0.attn.qkv_proj", "token_refiner.blocks.1.mlp.fc2"):
    w = m.get_parameter(name + ".weight")
    a = (torch.randn(8, w.shape[1], generator=gen) * 0.06).bfloat16()
    b = (torch.randn(w.shape[0], 8, generator=gen) * 0.06).bfloat16()
    if "attn" in name:
        key = "diffusion_model." + name
        adapter[key + ".lora_A.weight"], adapter[key + ".lora_B.weight"] = a, b
    else:
        key = "lora_unet_" + name.replace(".", "_")
        adapter[key + ".lora_down.weight"], adapter[key + ".lora_up.weight"] = a, b
    w.add_(b.float() @ a.float(), alpha=0.75)
save_file(adapter, out + "/refiner.safetensors")
ref["refined_lora"] = m.token_refiner(m.condition_proj(ref["context"][0])).unsqueeze(0).contiguous()

# VAE decoder: ComfyUI's class on a latent that needs tiles in both directions
import comfy.ldm.minimax.vae as V
vae = V.MiniMaxH3ImageVAE(num_layers=2)
sd = {}
for k, v in vae.state_dict().items():
    if k.startswith("latents_"): continue
    if k == "post_quant_conv.weight": sd[k] = torch.eye(24)[:, :, None, None] + 0.05 * torch.randn(v.shape)
    elif "norm" in k and k.endswith("weight") or "scale" in k: sd[k] = 1 + 0.1 * torch.randn(v.shape)
    else: sd[k] = torch.randn(v.shape) * (0.02 if k.endswith("bias") else 0.03)
    sd[k] = sd[k].to(torch.float16).float()
print(vae.load_state_dict(sd, strict=False)); vae = vae.float().requires_grad_(False)
save_file({k: v.to(torch.float16).contiguous() for k, v in sd.items() if not k.startswith(("encoder.", "quant_conv."))}, out + "/vae.safetensors")
for name, h, w in (("", 20, 34), ("_small", 6, 10)):
    z = torch.randn(1, 24, h, w); ref["vae_latent" + name] = z
    px = vae.decode(z[:, :, None])
    ref["vae_pixels" + name] = (px[0, :, 0].permute(1, 2, 0)[None].clamp(0, 1) * 255).round().to(torch.uint8).contiguous()

# Text: two layers of Qwen3 as in comfy/text_encoders/llama.py
D, HE, KV, T, N = 512, 8, 2, 40, 3
sd = {"model.embed_tokens.weight": torch.randn(64, D)}
for l in range(N):
    p = f"model.layers.{l}."
    for n, o, i in (("self_attn.q_proj", HE * 128, D), ("self_attn.k_proj", KV * 128, D), ("self_attn.v_proj", KV * 128, D), ("self_attn.o_proj", D, HE * 128),
                    ("mlp.gate_proj", 1024, D), ("mlp.up_proj", 1024, D), ("mlp.down_proj", D, 1024)): sd[p + n + ".weight"] = torch.randn(o, i) * 0.03
    for n, s in (("input_layernorm", D), ("post_attention_layernorm", D), ("self_attn.q_norm", 128), ("self_attn.k_norm", 128)): sd[p + n + ".weight"] = 1 + 0.1 * torch.randn(s)
sd = {k: v.to(torch.bfloat16).float() for k, v in sd.items()}
file, w = store(sd, [k for k in sd if "_proj" in k])
save_file({k: (v if v.dtype != torch.float32 or k.endswith("weight_scale") else v.to(torch.bfloat16)).contiguous() for k, v in file.items()}, out + "/text.safetensors")
ids = torch.randint(0, 64, (T,)); x = w["model.embed_tokens.weight"][ids][None]
inv = 1 / 5e6 ** (torch.arange(0, 128, 2).float() / 128); a = torch.arange(T).float()[:, None] * inv; a = torch.cat([a, a], -1)
rot = lambda v: v * a.cos() + torch.cat([-v[..., 64:], v[..., :64]], -1) * a.sin()
rms = lambda v, n: F.rms_norm(v, w[n].shape, w[n], 1e-6)
for l in range(N):
    p = f"model.layers.{l}."; h = rms(x, p + "input_layernorm.weight")
    s = lambda n, c: F.linear(h, w[p + f"self_attn.{n}_proj.weight"]).view(1, T, c, 128)
    q = rot(rms(s("q", HE), p + "self_attn.q_norm.weight").transpose(1, 2)); k = rot(rms(s("k", KV), p + "self_attn.k_norm.weight").transpose(1, 2)); v = s("v", KV).transpose(1, 2)
    o = F.scaled_dot_product_attention(q, k.repeat_interleave(HE // KV, 1), v.repeat_interleave(HE // KV, 1), is_causal=True)
    x = x + F.linear(o.transpose(1, 2).reshape(1, T, -1), w[p + "self_attn.o_proj.weight"])
    h = rms(x, p + "post_attention_layernorm.weight")
    x = x + F.linear(F.silu(F.linear(h, w[p + "mlp.gate_proj.weight"])) * F.linear(h, w[p + "mlp.up_proj.weight"]), w[p + "mlp.down_proj.weight"])
ref["ids"] = ids.int(); ref["text"] = x.contiguous()
save_file(ref, out + "/ref.safetensors")
print("ok", {k: float(v.float().abs().mean()) for k, v in ref.items()})
