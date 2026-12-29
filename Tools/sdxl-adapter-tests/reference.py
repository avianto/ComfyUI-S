# Reference values for `comfyui-s-server --sdxl-adapter-test <out>/ref.safetensors --package <SDXL .sdmlx> --adapter-models <models>`:
# runs the SDMLX Suite's own Python code on the CPU. Start it in an empty folder that has a subfolder "cn", with ComfyUI's Python.
import sys, os, types, json, time
sys.dont_write_bytecode=True
S=os.path.expanduser(os.environ['COMFYUI']); sys.path.insert(0,S); sys.argv=['x','--cpu']
import mlx.core as mx; mx.set_default_device(mx.cpu)
import numpy as np, torch
from PIL import Image
import folder_paths
M=os.environ['COMFY_MODELS']  # the models folder
for k,d in [('ipadapter','ipadapter'),('clip_vision','clip_vision'),('insightface','insightface')]:
    folder_paths.add_model_folder_path(k, f'{M}/{d}', is_default=True)
pk=types.ModuleType('sdmlx'); pk.__path__=[S+'/custom_nodes/sdmlx']; sys.modules['sdmlx']=pk
import sdmlx.nodes as N
from mlx.utils import tree_unflatten
from sdmlx.mlx_sd import controlnet_union as CU, model_io as MI
from sdmlx.mlx_sd.unet import UNetModel
from sdmlx.mlx_sd.config import UNetConfig
out={}; print('device', mx.default_device())
mx.random.seed(5)
f16=mx.float16
img=Image.open(S+'/.venv/lib/python3.13/site-packages/insightface/data/images/t1.jpg').convert('RGB')
img.save('cn/t1.png')
it=torch.from_numpy(np.asarray(img).astype(np.float32)/255)[None]
x=mx.random.normal((2,32,40,4)).astype(f16); ctx=mx.random.normal((2,77,2048)).astype(f16)*0.5; pooled=mx.random.normal((2,1280)).astype(f16)
ids=mx.array([[1024,1024,0,0,1024,1024]]*2).astype(mx.float32); t=mx.array([601.,601.]).astype(f16)
out.update(x=x,ctx=ctx,pooled=pooled,ids=ids,t=t)
# resize modes
for m in ["crop center","crop top","fit pad","stretch"]:
    out['fit '+m]=mx.array(np.asarray(N.resize_control_pil(img,320,256,m)))
# controlnet union
w=mx.load(M+'/ControlNet/diverse/xinsir-controlnet-union-sdxl-1.0-promax.safetensors')
cn=CU.ControlNetUnionModel(); mm=[]
for k,v in w.items(): mm+=CU.map_controlnet_union_weights(k,v.astype(f16))
cn.update(tree_unflatten(mm)); cn.set_dtype(f16); mx.eval(cn.parameters())
ci=mx.repeat(out['fit crop center'][None].astype(mx.float32)/255,2,axis=0).astype(f16)
t0=time.time()
d,m=cn(x,timestep=t,encoder_x=ctx,control_image=ci,control_type_idx=[3],conditioning_scale=mx.array(0.8,dtype=f16),text_time=(pooled,ids))
mx.eval(d,m); print('cn',time.time()-t0)
for i,a in enumerate(d+[m]): out[f'cn{i}']=a
del cn,w,mm
# clip + adapters
face=N.load_sdmlx_insightface('CPU'); adapters={}
for cv in ['H-14-laion2B-s32B-b79K','bigG-14-laion2B-39B-b160k']:
    clip=N.load_sdmlx_clip_vision_model(f'CLIP-ViT-{cv}.safetensors','float16'); tag=cv[0]
    z=torch.zeros((1,224,224,3)); neg=N.encode_sdmlx_clip_vision_for_ipadapter(clip,z,'stretch')
    for mo in (["crop center","fit pad"] if tag=='H' else ["crop center"]):
        v=N.encode_sdmlx_clip_vision_for_ipadapter(clip,it,mo)
        g=lambda o,k: (o[k] if isinstance(o,dict) else getattr(o,k))
        print(list(v) if isinstance(v,dict) else dir(v)[-6:])
        for k in ['penultimate_hidden_states','image_embeds']: out[f'clip {tag} {mo} {k}']=mx.array(np.array(g(v,k))).astype(mx.float32)
        if mo!="crop center": continue
        for a in (['ip-adapter_sdxl_vit-h.safetensors','ip-adapter-plus_sdxl_vit-h.safetensors','ip-adapter-plus-face_sdxl_vit-h.safetensors'] if tag=='H' else ['ip-adapter_sdxl.safetensors']):
            ad=N.load_sdmlx_ipadapter_model(a); plus='plus' in a
            c,u=N.project_standard_ipadapter_embeds(ad,v,neg if plus else None)
            out[f'tok {a} c']=c; out[f'tok {a} u']=u; adapters[a]=(ad,c,u)
    if tag=='H':
        for a in ['ip-adapter-faceid_sdxl.bin','ip-adapter-faceid-plusv2_sdxl.bin','ip-adapter-faceid-portrait_sdxl.bin','ip-adapter-faceid-portrait_sdxl_unnorm.bin']:
            ad=N.load_sdmlx_ipadapter_model(a)
            e,crop=N.extract_insightface_face_data(face,it,unnorm=bool(ad.get('is_portrait_unnorm')),aligned_crop=True,aligned_size=256)
            out[f'face {a}']=e; out['crop']=mx.array((crop[0].numpy()*255).round().astype(np.uint8))
            if ad.get('is_faceid_plusv2'):
                cv2=N.encode_sdmlx_clip_vision_for_ipadapter(clip,crop,'crop center')
                c,u=N.project_faceid_plusv2_embeds(ad,e,clip_vision_output=cv2,negative_clip_vision_output=neg,image_detail_transfer=1.0)
            else: c,u=N.project_faceid_base_or_portrait_embeds(ad,e)
            out[f'tok {a} c']=c; out[f'tok {a} u']=u; adapters[a]=(ad,c,u)
# unet
cfg=UNetConfig(block_out_channels=[320,640,1280],layers_per_block=[2]*3,transformer_layers_per_block=[1,2,10],num_attention_heads=[5,10,20],cross_attention_dim=[2048]*3,
  down_block_types=["DownBlock2D","CrossAttnDownBlock2D","CrossAttnDownBlock2D"],up_block_types=["CrossAttnUpBlock2D","CrossAttnUpBlock2D","UpBlock2D"][::-1],
  addition_embed_type="text_time",addition_time_embed_dim=256,projection_class_embeddings_input_dim=2816)
un=UNetModel(cfg)
uw=mx.load(os.path.join(os.environ['SDXL_PACKAGE'], 'unet.safetensors')); print(list(uw)[:3])
mm=list(uw.items()) if any('query_proj' in k or 'mid_blocks' in k for k in uw) else [p for k,v in uw.items() for p in MI.map_unet_weights(k,v)]
un.update(tree_unflatten(mm)); un.set_dtype(f16); mx.eval(un.parameters())
def run(**k):
    t0=time.time(); r=un(x,timestep=t,encoder_x=ctx,text_time=(pooled,ids),**k); mx.eval(r); print('unet',time.time()-t0,flush=True); return r
out['u base']=run()
out['u cn']=run(control_down_residuals=d,control_mid_residual=m)
N.ensure_unet_ipadapter_wrapped(un)
def ip(a,scal,w=0.7):
    ad,c,u=adapters[a]
    A=dict(ip_adapter=ad['ip_adapter'],cond=c,uncond=u,weight=w,weight_type='linear',embeds_scaling=scal,start_at=0.,end_at=1.)
    N.SDMLX_IPADAPTER_CONTEXT.update(adapters=[A],step_percent=0.3,use_cfg=True)
for s in ["V only","K+V","K+V w/ C penalty","K+mean(V) w/ C penalty"]:
    ip('ip-adapter-plus_sdxl_vit-h.safetensors',s); out['u ip '+s]=run()
ip('ip-adapter-faceid-plusv2_sdxl.bin',"V only",1.0)
sch=N.make_lora_schedule(mode='blend in',minimum_strength=0.2,maximum_strength=0.9,curve='s-curve',advanced=False,start_percent=0,end_percent=1)
ad=adapters['ip-adapter-faceid-plusv2_sdxl.bin'][0]
item=dict(name='f',path='x',strength_model=1.0,internal_lora_modules=N.internal_faceid_lora_modules(ad),schedule=sch)
print(N.prepare_scheduled_loras_for_unet(un,[item],f16)); N.SDMLX_LORA_CONTEXT['step_percent']=0.3
out['u faceid lora']=run()
N.SDMLX_IPADAPTER_CONTEXT.update(adapters=[])
out['u lora']=run()
tab=[]
for mo in N.LORA_SCHEDULE_MODES:
    for cu in N.LORA_SCHEDULE_CURVES:
        s=N.make_lora_schedule(mode=mo,minimum_strength=-0.5,maximum_strength=1.2,curve=cu,advanced=True,start_percent=0.1,end_percent=0.8)
        tab.append([N.schedule_effective_strength(s,p/20) for p in range(21)])
out['sched']=mx.array(tab)
mx.save_safetensors('cn/ref.safetensors',{k:mx.contiguous(v) for k,v in out.items()}); print('ok device', mx.default_device())
