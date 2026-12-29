# Reference values for `comfyui-s-server --flow-control-test <folder>`: ComfyUI's own ControlNet classes on the CPU, with small
# random models in the real file layouts. python reference.py <folder> [resize zimage qwen21 krea2 moss]
import os, sys, math
sys.dont_write_bytecode = True
S = os.path.expanduser(os.environ['COMFYUI']); sys.path.insert(0, S)
out = sys.argv[1]; parts = sys.argv[2:] or ['resize', 'zimage', 'qwen21', 'krea2', 'moss']; sys.argv = ['x', '--cpu']
import torch, comfy.ops, comfy.utils, comfy.latent_formats
from safetensors.torch import save_file
from types import SimpleNamespace as NS
torch.set_grad_enabled(False)
bf = torch.bfloat16
G = torch.Generator().manual_seed(7)
rnd = lambda *s: torch.randn(s, generator=G)

def fill(m):
    sd = {}
    for k, p in m.state_dict().items():
        if k.endswith('pad_token'): v = rnd(*p.shape) * 0.2
        elif p.ndim == 1: v = rnd(*p.shape) * (0.02 if k.endswith('bias') else 0.1) + (0 if k.endswith('bias') or 'text_norm' in k else 1)
        else: v = rnd(*p.shape) / math.sqrt(p.shape[1])
        sd[k] = v.to(bf)
    m.load_state_dict(sd, assign=True)
    return m, {k: v.contiguous() for k, v in sd.items()}

class VAE:  # stands in for the real one: block means of the pixels, scaled per channel
    def __init__(s, f, c, fmt): s.f, s.c, s.fmt = f, c, fmt
    def spacial_compression_encode(s): return s.f
    def encode(s, px):
        p = torch.nn.functional.avg_pool2d((px * 2 - 1).movedim(-1, 1).float(), s.f)
        return s.fmt.process_out(torch.stack([p[:, i % 3] * (i + 1) / 8 for i in range(s.c)], 1))  # so that process_in gives the block means

img = torch.rand(2, 170, 130, 3, generator=G); img = (torch.nn.functional.avg_pool2d(img.movedim(-1, 1), 9, 1, 4).movedim(1, -1) * 3 - 1).clamp(0, 1)
img = (img * 255).round() / 255
paint = img.flip(1)[:1]
mask = torch.zeros(1, 170, 130); mask[:, 40:120, 30:90] = 1
common = dict(pixels=(img * 255).round().to(torch.uint8), paint=(paint * 255).round().to(torch.uint8).contiguous(), mask=mask)

if 'resize' in parts:
    r = dict(common)
    for m in ['area', 'bilinear', 'bicubic', 'nearest', 'nearest-exact', 'lanczos']:
        for c in ['center', 'disabled']:
            for w, h in [(96, 144), (200, 208), (61, 47)]:
                r[f'{m} {c} {w} {h}'] = comfy.utils.common_upscale(img.movedim(-1, 1), w, h, m, c).movedim(1, -1).contiguous()
    save_file(r, out + '/resize.safetensors')

if 'zimage' in parts:
    from comfy.ldm.lumina.model import NextDiT
    from comfy.ldm.lumina.controlnet import ZImage_Control
    import comfy_extras.nodes_model_patch as P
    net, sd = fill(NextDiT(patch_size=2, in_channels=16, dim=3840, n_layers=3, n_heads=30, n_kv_heads=30, ffn_dim_multiplier=0.2, qk_norm=True, cap_feat_dim=2560,
                           axes_dims=[32, 48, 48], axes_lens=[1536, 512, 512], rope_theta=256.0, z_image_modulation=True, time_scale=1000.0, pad_tokens_multiple=32,
                           dtype=bf, operations=comfy.ops.manual_cast))
    save_file(sd, out + '/zimage.safetensors'); del sd
    x, ctx = rnd(1, 16, 18, 12), rnd(1, 21, 2560)
    r = dict(common, x=x, ctx=ctx)
    run = lambda to: net(x, torch.tensor([0.6]), ctx, 21, transformer_options=to)
    r['plain'] = run({})
    kinds = {'union21': dict(n_control_layers=15, additional_in_dim=17, refiner_control=True), 'union20': dict(n_control_layers=15, additional_in_dim=17, refiner_control=True, broken=True),
             'lite': dict(n_control_layers=3, additional_in_dim=17, refiner_control=True), 'v1': dict(n_control_layers=6)}
    for k, cfg in kinds.items():
        c, sd = fill(ZImage_Control(ffn_dim_multiplier=0.2, dtype=bf, operations=comfy.ops.manual_cast, **cfg))
        if k == 'union20':
            for n in ('weight', 'bias'): sd['control_noise_refiner.0.after_proj.' + n].zero_()
        f = {}
        for n, v in sd.items():  # the published files keep q, k and v apart and have no bias on to_out
            if n.endswith('attention.qkv.weight'):
                for a, t in zip('qkv', v.chunk(3)): f[n.replace('qkv', 'to_' + a)] = t.clone()
            else: f[n.replace('attention.out.', 'attention.to_out.0.').replace('attention.q_norm', 'attention.norm_q').replace('attention.k_norm', 'attention.norm_k')] = v
        save_file(f, f'{out}/zimage_{k}.safetensors'); del f
        for name, a in {'image': dict(image=img[:1]), 'all': dict(image=img[:1], inpaint_image=paint, mask=mask), 'inpaint': dict(image=None, inpaint_image=paint, mask=mask)}.items():
            if k == 'v1' and name != 'image': continue
            if 'mask' in a: a['mask'] = 1 - a['mask'][:, None, None]
            p = P.ZImageControlPatch(NS(model=c), VAE(8, 16, comfy.latent_formats.Flux()), strength=0.8, **a)
            r[f'{k} {name}'] = run({'patches': {'noise_refiner': [p], 'double_block': [p]}, 'sigmas': torch.tensor([0.6])})
            r[f'{k} {name} condition'] = p.encoded_image.contiguous()
            print(k, name, (r[f'{k} {name}'] - r['plain']).abs().mean() / r['plain'].abs().mean(), flush=True)
        del c, sd
    save_file({k: (v.float() if v.dtype == bf else v).contiguous() for k, v in r.items()}, out + '/zimage_ref.safetensors'); del net

if 'qwen21' in parts:
    import comfy.ldm.qwen_image21.model as Q, comfy_extras.nodes_model_patch as P, comfy.patcher_extension as PE
    net, sd = fill(Q.QwenImage21Transformer2DModel(num_layers=5, mlp_ratio=1, fused_mlp=False, dtype=bf, operations=comfy.ops.manual_cast))
    sd['transformer_blocks.31.attn.to_q.weight'] = torch.zeros(1, 1, dtype=bf)  # the loader looks for it; the test skips blocks 5...31
    save_file(sd, out + '/qwen21.safetensors'); del sd
    c, sd = fill(Q.QwenImage21FunControl(num_blocks=8, mlp_ratio=1, fused_mlp=False, dtype=bf, operations=comfy.ops.manual_cast))
    for n, v in sd.items():  # base blocks 5...31 do not exist here, nothing may be added there
        if 'after_proj' in n and int(n.split('.')[1]) > 1: v.zero_()
    save_file(sd, out + '/qwen21_control.safetensors'); del sd
    x, ctx, r0, r1 = rnd(1, 64, 10, 7), rnd(1, 12, 4096), rnd(1, 64, 4, 6), rnd(1, 64, 5, 5)
    r = dict(common, x=x, ctx=ctx, r0=r0, r1=r1)
    for ref in (False, True):
        kw = dict(ref_latents=[r0, r1], image_slots=[3, 7]) if ref else {}
        tag = 'ref ' if ref else ''
        r[tag + 'plain'] = net(x, torch.tensor([0.5]), ctx, **kw)
        for name, a in {'image': dict(image=img), 'all': dict(image=img, inpaint_image=paint, mask=mask)}.items():
            p = P.QwenImage21FunControlPatch(NS(model=c), VAE(16, 64, comfy.latent_formats.QwenImage21()), strength=0.8, **({'image': None} | a))
            p.injection_layers = list(range(0, 32, 4))
            to = {'sigmas': torch.tensor([0.5]), 'patches_replace': {'dit': {('single_block', i): P.QwenImage21FunControlBlockPatch(p, i, None) for i in (0, 4)}},
                  'wrappers': {PE.WrappersMP.DIFFUSION_MODEL: {None: [p.diffusion_model_wrapper]}}}
            r[tag + name] = net(x, torch.tensor([0.5]), ctx, transformer_options=to, **kw)
            r[name + ' condition'] = p.control.clone()
            print('qwen21', tag, name, (r[tag + name] - r[tag + 'plain']).abs().mean() / r[tag + 'plain'].abs().mean(), flush=True)
    save_file({k: (v.float() if v.dtype == bf else v).contiguous() for k, v in r.items()}, out + '/qwen21_ref.safetensors'); del net, c

if 'moss' in parts:
    from comfy.ldm.moss_image.model import MOSSImage
    for wide in (0, 256):
        G.manual_seed(3)
        m, sd = fill(MOSSImage(dim=256, ffn_dim=96, num_heads=2, num_layers=3, text_dim=32, latent_channels=128, dtype=bf, operations=comfy.ops.manual_cast))
        x, ctx, r0, r1, ctl = rnd(1, 128, 5, 7), rnd(1, 9, 32), rnd(1, 128, 4, 6), rnd(1, 128, 3, 3), rnd(1, 256, 5, 7)
        bias = torch.zeros(1, 9); bias[:, 2:5] = math.log(1.7)
        if wide == 0:
            f = {k: v for k, v in sd.items() if 'proj.q' not in k or 'qkv' not in k}; save_file(sd, out + '/moss.safetensors')
            r = dict(x=x, ctx=ctx, r0=r0, r1=r1, control=ctl, weights=bias)
        else:
            w, b = (rnd(256, 384) / math.sqrt(384)).to(bf), (rnd(256) * 0.02).to(bf)
            save_file({'video_embedder.weight': w.contiguous(), 'video_embedder.bias': b, 'layers.0.proj.q.lora_A.weight': torch.zeros(4, 256, dtype=bf),
                       'layers.0.proj.q.lora_B.weight': torch.zeros(256, 4, dtype=bf)}, out + '/moss_control.safetensors')
            m.video_embedder.weight = torch.nn.Parameter(w, False); m.video_embedder.bias = torch.nn.Parameter(b, False)
        pad = lambda t: torch.nn.functional.pad(t, (0, 0, 0, 0, 0, wide))
        go = lambda c=None, **k: m(torch.cat([x, torch.zeros_like(ctl) if c is None else c], 1) if wide else x, torch.tensor([0.7]), ctx, **k)
        t = 'wide ' if wide else ''
        r[t + 'plain'] = go()
        r[t + 'bias'] = go(context_attention_bias=bias)
        for n in ['index', 'index_timestep_zero', 'index_timestep_zero_isolated', 'index_timestep_zero_text_start']:
            r[t + n] = go(ref_latents=[pad(r0), pad(r1)], ref_latents_method=n)
            r[t + n + ' bias'] = go(ref_latents=[pad(r0), pad(r1)], ref_latents_method=n, context_attention_bias=bias)
        if wide: r['control'] = ctl; r['wide control'] = go(ctl * 0.7); r['wide control ref'] = go(ctl, ref_latents=[pad(r0)], ref_latents_method='index_timestep_zero')
    for k in r: print(k, r[k].abs().mean().item()) if k not in ('x', 'ctx') else None
    save_file({k: v.float().contiguous() for k, v in r.items()}, out + '/moss_ref.safetensors')

if 'krea2' in parts:
    # the widened projection of a control LoRA on [image latent, control latent], patches as in comfy/ldm/krea2/model.py
    from einops import rearrange
    first = (rnd(6144, 128) / math.sqrt(128)).to(bf)
    x, z, z2 = rnd(1, 16, 18, 12), rnd(2, 16, 18, 12), rnd(1, 16, 23, 17)
    def tokens(c): return torch.nn.functional.linear(rearrange(torch.cat([x, c], 1), 'b c (h ph) (w pw) -> b (h w) (c ph pw)', ph=2, pw=2).to(bf), first)
    r = {'x': x, 'z': z, 'z2': z2}
    for k, c in {'0': z[:1], '1': z[1:], 'resized': comfy.utils.common_upscale(z2, 12, 18, 'bilinear', 'disabled')}.items():
        r['tokens ' + k] = (tokens(c).float() - tokens(torch.zeros_like(x)).float()).contiguous()
    save_file({'diffusion_model.first.weight': first.contiguous()}, out + '/krea2_control.safetensors')
    save_file(r, out + '/krea2_ref.safetensors')
