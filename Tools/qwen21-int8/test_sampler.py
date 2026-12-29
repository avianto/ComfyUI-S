"""Run the Release server with the benchmark's models. Test automatic Turbo sigmas and duplicate handling."""
from pathlib import Path
import os
import sys
import tempfile
import numpy as np
from PIL import Image

tools = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(tools / 'model-catalog'), str(tools / 'sampler-tests')]
from test_detection import server
from flux3 import node, run, FOX

LABEL = 'Qwen Image 2.1 / Qwen Turbo r128 / 8-step'
PORT = 18295


def test(root, bench):
    for sub in ('app', 'models', 'input', 'output', 'data', 'temp/previews'):
        (root / sub).mkdir(parents=True, exist_ok=True)
    os.environ.update(COMFYSWIFT_APP_DATA=str(root / 'app'), COMFYSWIFT_INT8_GPU='1', COMFYSWIFT_ANE='0')
    files = {'diffusion_models/merged.safetensors': 'merged-int8',
             'text_encoders/qwen3vl_8b_bf16.safetensors': 'encoder',
             'vae/qwen_image_2.1_vae_bf16.safetensors': 'vae',
             'loras/renamed.safetensors': 'turbo',
             'SDMLX/AccelerationPatches/Qwen-Image-2.1-qwen-turbo-r128.sdmlxpatch/patch.safetensors': 'turbo'}
    for dest, key in files.items():
        link = root / 'models' / dest
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to((bench / (key + '.safetensors')).resolve(strict=True))
    with server(root, port=PORT) as get:
        info = get('object_info/SDMLX_KSampler')['SDMLX_KSampler']
        assert LABEL in info['input']['required']['speed_patch'][0]
        def render(name, steps=8, strength=1., duplicate=False, patch='None'):
            graph = {
                '1': node('SDMLX_CheckpointLoader', ckpt_name='diffusion_models/merged.safetensors',
                          memory_assist='auto', source_contract='auto'),
                '2': node('SDMLXQwen21Conditioning', clip=['1', 1], prompt=FOX, negative_prompt='',
                          resolution=512, vae=['1', 2]),
                '3': node('SDMLX_KSampler', sdmlx_model=['6' if duplicate else '1', 0], mlx_vae=['1', 2],
                          positive=['2', 0], negative=['2', 1], latent_image=['2', 2], seed=12842,
                          steps=steps, cfg=1., sampler_name='euler', scheduler='simple', denoise=strength,
                          force_no_cfg=False, speed_patch=patch, patch_strength=1.,
                          spectrum_acceleration='off', preview=False),
                '4': node('SaveImage', images=['3', 0], filename_prefix=name)}
            if duplicate:
                graph['6'] = node('SDMLX_LoraLoader', sdmlx_model=['1', 0], lora_name='renamed.safetensors',
                                  strength=1., enabled=True)
            log = root / 'server.log'
            offset = log.stat().st_size
            status, err, out = run(graph, PORT, timeout=300)
            assert status == 'success', (status, err)
            event = log.read_bytes()[offset:].decode()
            assert ('using the 8-step sigma curve' in event) == (steps == 8 and strength == 1), event[-1600:]
            if duplicate:
                assert 'skipping Turbo r128' in event
            if patch == LABEL:
                assert 'Patch strength is fixed' in event
            image = out['4']['images'][0]
            with Image.open(root / 'output' / image['subfolder'] / image['filename']) as im:
                pixels = np.array(im.convert('RGB'))
            assert pixels.shape == (512, 512, 3) and pixels.std() > 5
            print('PASS', name, flush=True)
            return pixels
        normal = render('auto')
        assert np.array_equal(normal, render('duplicate-patch', patch=LABEL))
        assert np.array_equal(normal, render('duplicate-lora', duplicate=True))
        render('partial-denoise', strength=.5)
        render('custom-steps', steps=4)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(tmp).resolve(), Path(sys.argv[1]))
