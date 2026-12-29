# python convergence.py <empty work folder> <comfyui-s-server binary>   (needs numpy, scipy, safetensors)
# Self-check of the app's samplers: deterministic ones must converge to the exact ODE solution at their order.
import json,subprocess,sys,numpy as np
from safetensors.numpy import save_file,load_file
from scipy.stats import beta
W,srv=sys.argv[1:3]; r=np.random.default_rng(3); sh=(1,4,8,8)
save_file({"a":(0.5+r.random(sh)).astype('f4'),"b":(r.standard_normal(sh)*.6).astype('f4'),"x":r.standard_normal(sh).astype('f4'),"noise":r.standard_normal((4,)+sh).astype('f4')},W+'/data.safetensors')
S="euler heun heunpp2 dpm_2 lms ipndm ipndm_v deis dpmpp_2m res_multistep gradient_estimation exp_heun_2_x0 uni_pc uni_pc_bh2 res_2s_ode res_3s_ode res_2m_ode res_3m_ode deis_2m_ode deis_3m_ode".split()
def grid(flow,n): return (np.linspace(.95,.05,n+1) if flow else np.geomspace(10,.1,n+1)).tolist()
N=[20,40,80]; runs=[]
def add(i,s,f,n): runs.append(dict(id=i,sampler=s,sigmas=grid(f,n),flow=f,sigma_min=.001 if f else .03,sigma_max=1. if f else 14.6,first=.9999 if f else None))
for f in (True,False):
    add(f"ref/{f}","heun",f,600)
    for s in S:
        for n in N: add(f"{s}/{f}/{n}",s,f,n)
tab=(np.arange(1,1001)/1000); tab=3*tab/(1+2*tab)
cur=[dict(id=f"{nm}/{k}",name=nm,steps=k,table="t") for nm in("beta","beta57") for k in(4,8,20,30)]
json.dump(dict(tables={"t":tab.tolist()},curves=cur,runs=runs),open(W+'/cases.json','w'))
print(subprocess.run([srv,'--sampler-test',W],capture_output=True,text=True,check=True).stdout)
g=json.load(open(W+'/swift.json'))
for c in cur:
    p=(.6,.6) if c['name']=='beta' else (.5,.7); ix=np.rint(beta.ppf(1-np.linspace(0,1,c['steps'],endpoint=False),*p)*999).astype(int)
    e=[tab[i] for k,i in enumerate(ix) if k==0 or i!=ix[k-1]]+[0.]
    print(c['id'],'ok' if np.allclose(e,g[c['id']],atol=1e-9) else 'DIFF')
o=load_file(W+'/swift.safetensors')
for s in S:
    print(f"{s:22}",*[f"{'flow' if f else 'eps '} "+' '.join(f"{np.abs(o[f'{s}/{f}/{n}']-o[f'ref/{f}']).max():.1e}" for n in N)+' |' for f in(True,False)])
