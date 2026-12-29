"""Compares the app's schedules and samplers with ComfyUI's (and RES4LYF's, if a copy is given).

    python compare.py --comfy <ComfyUI folder> --server <comfy-swift-server binary> [--res4lyf <folder>] --work <folder>

Both sides get the same small stand-in model, sigmas and noise, so differences come from the sampler mathematics only.
Run with ComfyUI's Python. Nothing is installed or changed.
"""
import argparse, importlib, inspect, json, math, os, subprocess, sys, types

ap = argparse.ArgumentParser()
ap.add_argument("--comfy", required=True); ap.add_argument("--server", required=True)
ap.add_argument("--res4lyf"); ap.add_argument("--work", required=True)
opt = ap.parse_args()
sys.argv = sys.argv[:1]
sys.path.insert(0, opt.comfy)
import torch
from safetensors.torch import save_file, load_file
import comfy.samplers as cs, comfy.model_sampling as ms
import comfy.k_diffusion.sampling as kd
from comfy.extra_samplers import uni_pc

torch.manual_seed(7)
shape = (1, 4, 8, 8)
data = {"a": 0.5 + torch.rand(shape), "b": torch.randn(shape) * 0.6, "x": torch.randn(shape), "noise": torch.randn((64,) + shape)}
A, B = data["a"], data["b"]
res = None
if opt.res4lyf:
    sys.modules.setdefault("pywt", types.ModuleType("pywt"))
    # RES4LYF registers web routes while loading; a stand-in takes them, no server runs
    from server import PromptServer
    from unittest.mock import MagicMock
    route = lambda *a, **k: (lambda f: f)
    PromptServer.instance = MagicMock(supports=["custom_nodes_from_web"], client_id=None, routes=types.SimpleNamespace(get=route, post=route))
    sys.path.insert(0, os.path.dirname(opt.res4lyf.rstrip("/")))
    name = os.path.basename(opt.res4lyf.rstrip("/"))
    res = types.SimpleNamespace(pkg=importlib.import_module(name))
    res.noise = importlib.import_module(name + ".beta.rk_noise_sampler_beta")


# schedules
def flow_sampling(shift, n=1000):
    m = ms.ModelSamplingDiscreteFlow(); m.set_parameters(shift=shift, timesteps=n); return m

class Eps(ms.ModelSamplingDiscrete, ms.EPS):
    def percent_to_sigma(self, p): return float(self.sigma_max) * (1 - p) ** 3

class Flow(ms.ModelSamplingDiscreteFlow, ms.CONST):
    def percent_to_sigma(self, p): return 1 - p  # as in SamplerTest.swift

samplings = {"flow1": flow_sampling(1.0), "flow3": flow_sampling(3.0), "flow1.15_10k": flow_sampling(1.15, 10000), "sdxl": Eps(None)}
curves, want = [], {}
for t, m in samplings.items():
    for name in ["karras", "exponential", "beta", "linear_quadratic", "kl_optimal", "ddim_uniform", "beta57", "bong_tangent"]:
        if name == "bong_tangent" and not res: continue
        if name == "beta57": f = lambda m, n: cs.beta_scheduler(m, n, alpha=0.5, beta=0.7)
        else: f = lambda m, n, name=name: cs.calculate_sigmas(m, name, n)
        for steps in [1, 2, 3, 4, 5, 6, 8, 9, 12, 20, 25, 30, 50]:
            id_ = f"{t}/{name}/{steps}"
            try: want[id_] = [float(v) for v in f(m, steps)]
            except Exception as e: print("reference fails:", id_, type(e).__name__, e); continue
            curves.append(dict(id=id_, name=name, steps=steps, table=t))


# samplers
class Toy:
    """The part of ComfyUI's model wrappers that the samplers look at."""
    def __init__(self, sampling):
        self.model_sampling = sampling
        self.model_patcher = types.SimpleNamespace(get_model_object=lambda n: sampling, model_options={}, model=types.SimpleNamespace(model_sampling=sampling, model_config=None, diffusion_model=types.SimpleNamespace()))
        self.inner_model = self
        self.conds = {}
        self.sigmas = None
        self.cfg = 2.0
        self.device = torch.device("cpu")
        self.diffusion_model = torch.nn.Identity()
    def toy(self, x, s, k): return torch.tanh(x * A.to(x) / (1 + s)) + B.to(x) * (s / (1 + s)) * k
    def __call__(self, x, sigma, model_options={}, seed=None, **kw):
        s = sigma.reshape(-1)[0].to(x)
        u, c = self.toy(x, s, 0.5), self.toy(x, s, 1.0)
        den = u + (c - u) * 2
        for f in model_options.get("sampler_post_cfg_function", []):
            den = f(dict(denoised=den, uncond_denoised=u, cond_denoised=c, cond_scale=2.0, sigma=sigma, input=x, model=self, cond=[], uncond=[], model_options=model_options))
        return den

class Noise:
    def __init__(self): self.i = 0; self.half = None; self.generator = torch.Generator()
    def __call__(self, *a, **k): return self.next()
    def next(self): n = data["noise"][self.i % 64].clone(); self.i += 1; return n  # RES4LYF normalizes in place
    def plain(self, *a, **k): return self.next()
    def brownian(self, s, t):
        """dpmpp_sde asks for [s, mid] and then [s, next] of one path"""
        s, t = float(s), float(t)
        if self.half is None:
            n = self.next(); self.half = (s, t, n); return n
        s0, mid, n1 = self.half; self.half = None; n2 = self.next()
        return (n1 * math.sqrt(s0 - mid) + n2 * math.sqrt(mid - t)) / math.sqrt(s0 - t)

RES = {}
if res:
    beta = importlib.import_module(res.pkg.__name__ + ".beta")
    for n in ["res_2s", "res_3s", "res_2m", "res_3m", "deis_2m", "deis_3m"]:
        RES[n] = getattr(beta, "sample_" + n); RES[n + "_ode"] = getattr(beta, "sample_" + n + "_ode")

def reference(sampler, sigmas, flow, sampling):
    model, noise = Toy(sampling), Noise()
    sig = torch.tensor(sigmas, dtype=torch.float32)
    x = data["x"] * (1.0 if flow else sigmas[0])
    if sampler in RES:
        res.noise.RK_NoiseSampler._build_noise_sampler = lambda self, cls, x, seed, latent_shapes=None: noise
        return RES[sampler](model, x, sig, extra_args={"model_options": {}, "seed": 1}, disable=True)
    f = getattr(kd, "sample_" + sampler)
    kw = {}
    if "noise_sampler" in inspect.signature(f).parameters:
        kw["noise_sampler"] = noise.brownian if sampler.startswith("dpmpp_sde") else noise.plain
    return f(model, x, sig, extra_args={"model_options": {}, "seed": 1}, disable=True, **kw)

kd.sample_ddim = kd.sample_euler
kd.sample_uni_pc, kd.sample_uni_pc_bh2 = uni_pc.sample_unipc, uni_pc.sample_unipc_bh2
names = [n for n in cs.KSampler.SAMPLERS if n not in ("dpm_fast", "dpm_adaptive", "rk", "legacy_rk") and n not in RES and not n.startswith(("res_5", "res_6", "rk_"))] + list(RES)
flow_m, eps_m = Flow(), Eps(None)
flow_m.set_parameters(shift=3.0)
calc = cs.calculate_sigmas
sets = {
    "flow8": (True, flow_m, calc(flow_m, "simple", 8)), "flow4": (True, flow_m, calc(flow_m, "sgm_uniform", 4)),
    "flow20beta": (True, flow_m, calc(flow_m, "beta", 20)), "flowpart": (True, flow_m, calc(flow_m, "simple", 12)[-7:]),
    "flow2": (True, flow_m, calc(flow_m, "simple", 2)), "flow1": (True, flow_m, calc(flow_m, "simple", 1)),
    "sdxl10": (False, eps_m, calc(eps_m, "karras", 10)), "sdxl20": (False, eps_m, calc(eps_m, "normal", 20)),
    "sdxlpart": (False, eps_m, calc(eps_m, "karras", 14)[-8:]), "sdxl3": (False, eps_m, calc(eps_m, "sgm_uniform", 3)),
    "sdxl1": (False, eps_m, calc(eps_m, "normal", 1)),
}
runs, ref = [], {}
for key, (flow, m, sig) in sets.items():
    sig = [float(s) for s in sig]
    # RES4LYF's last step tests sigma == sigma_min exactly; a rounding difference makes it stop there with that noise left in
    if len(sig) > 2 and 0 < abs(sig[-2] - float(m.sigma_min)) < 1e-4:
        print(f"{key}: last sigma {sig[-2]!r} set to sigma_min {float(m.sigma_min)!r}"); sig[-2] = float(m.sigma_min)
    for n in names:
        id_ = f"{n}/{key}"
        try: ref[id_] = reference(n, list(sig), flow, m).float()
        except Exception as e: print("reference fails:", id_, type(e).__name__, str(e)[:150])
        runs.append(dict(id=id_, sampler=n, sigmas=sig, flow=flow, sigma_min=float(m.sigma_min), sigma_max=float(m.sigma_max), first=float(m.percent_to_sigma(1e-4)) if flow else None))

os.makedirs(opt.work, exist_ok=True)
tables = {k: [float(v) for v in m.sigmas] for k, m in samplings.items()}
json.dump(dict(tables=tables, curves=curves, runs=runs), open(opt.work + "/cases.json", "w"))
save_file({k: v.contiguous() for k, v in data.items()}, opt.work + "/data.safetensors")
print(subprocess.run([opt.server, "--sampler-test", opt.work], capture_output=True, text=True, check=True).stdout)

got = json.load(open(opt.work + "/swift.json"))
worst, bad = {}, []
for c in curves:
    a, b = want[c["id"]], got.get(c["id"])
    d = max(abs(p - q) / max(1, abs(p)) for p, q in zip(a, b)) if b and len(a) == len(b) else math.inf
    worst[c["name"]] = max(worst.get(c["name"], 0), d)
    if d > 1e-4: bad.append((c["id"], d, a[:6], (b or [])[:6]))
print("SCHEDULES (largest difference)")
for k, v in worst.items(): print(f"  {k:18} {v:.1e}")
for b in bad[:12]: print("  !!", *b)
out = load_file(opt.work + "/swift.safetensors")
print("SAMPLERS (largest difference relative to the reference's spread)")
print(" " * 30 + " ".join(f"{k:>10}" for k in sets))
for n in names:
    cells = []
    for key in sets:
        id_ = f"{n}/{key}"
        cells.append("ref-err" if id_ not in ref else "MISSING" if id_ not in out else f"{float((out[id_] - ref[id_]).abs().max() / ref[id_].std()):.1e}")
    print(f"  {n:28}" + " ".join(f"{c:>10}" for c in cells))
