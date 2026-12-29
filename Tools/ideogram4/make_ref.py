# Random-weight reference for the Swift Ideogram 4.6 transformer: the official forward (modeling_ideogram4_6.py, transcribed)
# with ComfyUI's wrapper packing (comfy/ldm/ideogram4/model.py _forward), float32.
import math, sys, torch, torch.nn.functional as F
from safetensors.torch import save_file
torch.manual_seed(0)
out_dir = sys.argv[1]
D, H, HD, L, I, A = 512, 2, 256, 2, 128, 64
TAPS, HID = 13, 32
LLM = TAPS * HID
def rnd(*s, std=0.05): return (torch.randn(*s) * std).to(torch.bfloat16).float()
W = {}
def lin(name, o, i, bias=True, std=0.05):
    W[name + ".weight"] = rnd(o, i, std=std)
    if bias: W[name + ".bias"] = rnd(o, std=0.02)
def norm(name, n): W[name + ".weight"] = (1 + torch.randn(n) * 0.1).to(torch.bfloat16).float()
lin("input_proj", D, 128); lin("ref_latent_proj", D, 512); norm("llm_cond_norm", LLM); lin("llm_cond_proj", D, LLM)
lin("t_embedding.mlp_in", D, D); lin("t_embedding.mlp_out", D, D); lin("adaln_proj", A, D)
W["embed_image_indicator.weight"] = rnd(2, D, std=0.5); W["reference_latent_indicator.weight"] = rnd(2, D, std=0.5)
for l in range(L):
    p = f"layers.{l}."
    lin(p + "attention.qkv", 3 * D, D, bias=False); norm(p + "attention.norm_q", HD); norm(p + "attention.norm_k", HD)
    lin(p + "attention.o", D, D, bias=False)
    lin(p + "feed_forward.w1", I, D, bias=False); lin(p + "feed_forward.w2", D, I, bias=False); lin(p + "feed_forward.w3", I, D, bias=False)
    for n in ["attention_norm1", "ffn_norm1", "attention_norm2", "ffn_norm2"]: norm(p + n, D)
    lin(p + "adaln_modulation", 4 * D, A, std=0.2)
W["final_layer.linear.weight"] = rnd(128, D); W["final_layer.linear.bias"] = rnd(128, std=0.02)
lin("final_layer.adaln_modulation", D, A, std=0.2)

def rms(x, w, eps): return F.rms_norm(x, w.shape, w, eps)
def mrope(pos):  # pos (L, 3)
    inv = 1.0 / (5e6 ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
    freqs = pos.T.float()[:, :, None] * inv[None, None, :]  # (3, L, 128)
    ft = freqs[0].clone()
    for axis, off, sec in ((1, 1, 20), (2, 2, 20)):
        idx = torch.arange(off, sec * 3, 3); ft[..., idx] = freqs[axis][..., idx]
    emb = torch.cat((ft, ft), -1)
    return emb.cos(), emb.sin()
def rot(x):
    h = x.shape[-1] // 2; return torch.cat((-x[..., h:], x[..., :h]), -1)
def sinus(t, dim):
    half = dim // 2; freq = torch.exp(torch.arange(half, dtype=torch.float32) * -(math.log(1e4) / (half - 1)))
    e = t[..., None] * freq; return torch.cat([torch.sin(e), torch.cos(e)], -1)

def forward(llm, ref_tokens, img_tokens, t, pos):
    tc = sinus(torch.tensor([1e4 * t]), D)
    tc = F.linear(F.silu(F.linear(tc, W["t_embedding.mlp_in.weight"], W["t_embedding.mlp_in.bias"])), W["t_embedding.mlp_out.weight"], W["t_embedding.mlp_out.bias"])
    ad = F.silu(F.linear(tc, W["adaln_proj.weight"], W["adaln_proj.bias"]))[:, None]
    parts = [F.linear(rms(llm, W["llm_cond_norm.weight"], 1e-6), W["llm_cond_proj.weight"], W["llm_cond_proj.bias"])]
    Lt = llm.shape[1]
    if ref_tokens is not None: parts.append(F.linear(ref_tokens, W["ref_latent_proj.weight"], W["ref_latent_proj.bias"]))
    parts.append(F.linear(img_tokens, W["input_proj.weight"], W["input_proj.bias"]))
    h = torch.cat(parts, 1); Li = img_tokens.shape[1]; Lc = h.shape[1] - Li
    isimg = torch.zeros(h.shape[1], dtype=torch.long); isimg[Lc:] = 1
    h = h + W["embed_image_indicator.weight"][isimg]
    isref = torch.zeros(h.shape[1], dtype=torch.long); isref[Lt:Lc] = 1
    h = h + W["reference_latent_indicator.weight"][isref]
    cos, sin = mrope(pos)
    for l in range(L):
        p = f"layers.{l}."
        mod = F.linear(ad, W[p + "adaln_modulation.weight"], W[p + "adaln_modulation.bias"])
        sm, gm, sf, gf = mod.chunk(4, -1); gm, gf = torch.tanh(gm), torch.tanh(gf); sm, sf = 1 + sm, 1 + sf
        x = rms(h, W[p + "attention_norm1.weight"], 1e-5) * sm
        B, S, _ = x.shape
        qkv = F.linear(x, W[p + "attention.qkv.weight"]).view(B, S, 3, H, HD)
        q, k, v = qkv.unbind(2)
        q = rms(q, W[p + "attention.norm_q.weight"], 1e-5).transpose(1, 2); k = rms(k, W[p + "attention.norm_k.weight"], 1e-5).transpose(1, 2); v = v.transpose(1, 2)
        q = q * cos + rot(q) * sin; k = k * cos + rot(k) * sin
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, S, D)
        h = h + gm * rms(F.linear(o, W[p + "attention.o.weight"]), W[p + "attention_norm2.weight"], 1e-5)
        x = rms(h, W[p + "ffn_norm1.weight"], 1e-5) * sf
        ff = F.linear(F.silu(F.linear(x, W[p + "feed_forward.w1.weight"])) * F.linear(x, W[p + "feed_forward.w3.weight"]), W[p + "feed_forward.w2.weight"])
        h = h + gf * rms(ff, W[p + "ffn_norm2.weight"], 1e-5)
    scale = 1 + F.linear(F.silu(ad), W["final_layer.adaln_modulation.weight"], W["final_layer.adaln_modulation.bias"])
    return F.linear(F.layer_norm(h[:, Lc:], (D,), eps=1e-6) * scale, W["final_layer.linear.weight"], W["final_layer.linear.bias"])

# ComfyUI wrapper (comfy/ldm/ideogram4/model.py Ideogram4Transformer2DModel._forward)
def img_to_tokens(x):
    B, C, gh, gw = x.shape; return x.view(B, 32, 2, 2, gh, gw).permute(0, 4, 5, 2, 3, 1).reshape(B, gh * gw, C)
def tokens_to_img(t, gh, gw):
    B, C = t.shape[0], t.shape[-1]; return t.reshape(B, gh, gw, 2, 2, 32).permute(0, 5, 3, 4, 1, 2).reshape(B, C, gh, gw)
def ref_to_tokens(r):
    pad = (0, (2 - r.shape[3] % 2) % 2, 0, (2 - r.shape[2] % 2) % 2)
    r = F.pad(r, pad, mode="circular"); B, C, h, w = r.shape
    r = r.view(B, 32, 2, 2, h // 2, 2, w // 2, 2).permute(0, 4, 6, 5, 2, 7, 3, 1)
    return r.reshape(B, (h // 2) * (w // 2), C * 4), h // 2, w // 2
def grid(gh, gw, off):
    hi = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1); wi = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
    return torch.stack([torch.zeros_like(hi), hi, wi], 1) + off
def comfy_forward(x, sigma, ctx, refs):
    gh, gw = x.shape[-2:]; t = 1 - sigma
    if refs: ctx = ctx[:, :-3]
    Lt = ctx.shape[1]; pos = [torch.arange(Lt).view(-1, 1).expand(Lt, 3)]
    rt = None
    if refs:
        rt = []; start = Lt
        for r in refs:
            tok, rh, rw = ref_to_tokens(r); rt.append(tok); pos.append(grid(rh, rw, start)); start += max(rh, rw) + 1
        rt = torch.cat(rt, 1)
    pos.append(grid(gh, gw, 65536))
    out = forward(ctx, rt, img_to_tokens(x), t, torch.cat(pos))
    return -tokens_to_img(out, gh, gw)

lat = torch.randn(1, 128, 6, 8); ctx = torch.randn(1, 12, LLM); ref = torch.randn(1, 128, 5, 7); ref2 = torch.randn(1, 128, 4, 4)
out_t2i = comfy_forward(lat, 0.7, ctx, [])
out_edit = comfy_forward(lat, 0.3, ctx, [ref, ref2])
save_file({k: v.to(torch.bfloat16).contiguous() for k, v in W.items()}, out_dir + "/weights.safetensors")
# schedule (ComfyUI ideogram4_sigmas, float64 then float32)
def sched(n, w, h, mu, std, alpha):
    mean = mu + alpha * math.log((w * h) / (512 * 512)); u = torch.linspace(0, 1, n + 1, dtype=torch.float64)
    t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t = t.clamp(1 / (1 + math.exp(0.5 * 18)), 1 / (1 + math.exp(0.5 * -15)))
    s = (1 - t).flip(0); s[-1] = 0; return s.float()
save_file({"latent": lat, "context": ctx, "ref": ref, "ref2": ref2, "out_t2i": out_t2i.contiguous(), "out_edit": out_edit.contiguous(),
           "sched_1024": sched(12, 1024, 1024, 1.25, 2.25, 0.25), "sched_1344x768": sched(12, 1344, 768, 1.25, 2.25, 0.25)}, out_dir + "/ref.safetensors")
print("ok", out_t2i.abs().mean().item(), out_edit.abs().mean().item())
