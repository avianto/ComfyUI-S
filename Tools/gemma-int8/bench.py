"""Six LTX encoders, two scenes. Use the same CLI and two-stage settings for every clip."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

import av
import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[2]
MODES = ['bf16', '8bit', '4bit', 'full', 'mse', 'hq']
SCENES = {
    'fox': (12842, 'A red fox with thick winter fur trots through powdery snow in a quiet pine forest. The camera tracks it from the side in a medium shot, tiny snowflakes catch the warm sunlight. Realistic nature documentary. Soft crunching footsteps in snow, faint birdsong.'),
    'lake': (17051, 'A single small yellow sailboat glides across a blue alpine lake, a white sail billows in the breeze. Sun glints on ripples in the foreground, distant snow-covered peaks. Steady wide shot, realistic photography, the sound of water gently lapping against the hull.'),
}


def render(args, scene, mode):
    seed, prompt = SCENES[scene]
    out = args.output / f'{scene}-{mode}'
    if (out/'result.json').exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    models = args.models
    enc = models/'SDMLX/text_encoders'
    if mode in ('bf16', '8bit', '4bit'):
        gemma = enc/f'gemma-3-12b-it-{mode}.sdmlx'
    else:
        gemma = (args.converted or enc)/f'gemma-3-12b-it-int8-convrot-{mode}.sdmlx'
    up = models/'latent_upscale_models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors'
    video = out/'video.mp4'
    cli = ROOT/'dist/ComfyUI-S.app/Contents/MacOS/comfyui-s-server'
    for f in (args.checkpoint, gemma, up, cli):
        if not f.exists():
            raise FileNotFoundError(f)
    if video.exists():
        raise FileExistsError(video)
    env = dict(os.environ, COMFYSWIFT_APP_DATA=str(ROOT/'.xcbuild/gemma-int8/app'),
               COMFYSWIFT_INT8_GPU='all', COMFYSWIFT_ANE='0', LTX_TIMING='1', LTX_AS_STORED='0',
               LTX_KEEP='0', LTX_COMPUTE='genau', COMFYSWIFT_HALF_ATTENTION='1',
               LTX_DUMP=str(out/'final.safetensors'), LTX_DUMP1=str(out/'first.safetensors'))
    cmd = [cli,'--ltx-generate',args.checkpoint,'--gemma',gemma,'--upscaler',up,'--two-stage','1',
           '--prompt',prompt,'--seed',str(seed),'--width','640','--height','384','--frames','25',
           '--fps','24','--cache-gb','2','--out',video]
    print(scene, mode, time.strftime('%H:%M:%S'), flush=True)
    with (out/'run.log').open('w') as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    text = (out/'run.log').read_text()
    if 'Step 11/11' not in text or 'LTX projections: INT8 1344' not in text:
        raise RuntimeError(out)
    if mode in ('full', 'mse', 'hq'):
        n = 308 if mode == 'hq' else 336
        if f'ConvRot {mode}: {n} GPU INT8 projections' not in text:
            raise RuntimeError('Check INT8 acceleration in ' + str(out))
    times = {k:float(v) for k,v in re.findall(
        r'(Text total|Transformer loaded in|Stage 1|Stage 2|Upsampler|Decoder|completed in|peak):? ([0-9.]+) (?:s|GB)', text)}
    for stage in ['first', 'final']:
        tensors = load_file(out/(stage+'.safetensors'))
        for key in ('audio','video'):
            if not np.isfinite(tensors[key]).all():
                raise RuntimeError('Non-finite ' + key)
    with av.open(str(video)) as stream:
        if not stream.streams.audio or sum(1 for _ in stream.decode(video=0)) != 25:
            raise RuntimeError('Incomplete video')
    result = dict(scene=scene, mode=mode, seed=seed, prompt=prompt, checkpoint=args.checkpoint.name,
                  upscaler=up.name, encoder=gemma.name, times=times)
    (out/'result.json').write_text(json.dumps(result, indent=2))
    print(times, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--converted', type=Path)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=MODES,
                        help='Render only the selected encoders for both scenes')
    args = parser.parse_args()
    for scene, order in [('fox', MODES), ('lake', ['hq','mse','full','bf16','8bit','4bit'])]:
        for mode in order:
            if mode in args.modes:
                render(args, scene, mode)
