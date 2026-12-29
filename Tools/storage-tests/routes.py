"""Run only against a disposable test instance, using its new, isolated data folder."""
import json, sys, time, unicodedata, urllib.request, urllib.parse
from pathlib import Path
base=Path(sys.argv[1]).resolve()
port=int(sys.argv[2])
def call(path, body=None, raw=False, method=None):
    req=urllib.request.Request('http://127.0.0.1:%s/api/' % port + path, method=method,
        data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=12) as res:
        data=res.read()
        return data if raw else json.loads(unicodedata.normalize("NFC", data.decode()))
for _ in range(60):
    try:
        args=call('system_stats')['system']['argv']
        break
    except OSError:
        time.sleep(.25)
else: raise RuntimeError('Test server not available')
assert str(base/'standalone')==args[args.index('--data')+1]
assert call('comfyswift/busy')=={'busy':False}
root=base/'root'
assert not (base/'standalone/user').exists() and not (base/'standalone/input').exists()
q=lambda s:urllib.parse.quote(s,safe='')
file='workflows/Unterordner/Ä Test.json'
draft='comfyswift/storage.json'
test={'test':'ÄÖÜ','nested':{'n':2}}
for rel,dest in [(file,root/file),(draft,root/'session/storage.json'),('subgraphs/graph.json',root/'session/subgraphs/graph.json')]:
    path='userdata/'+q(rel)
    receipt=call(path+'?overwrite=true',test)
    assert receipt==rel, (receipt,rel)
    assert json.loads(dest.read_bytes())==test and call(path)==test
assert 'Unterordner/Ä Test.json' in call('userdata?dir=workflows&recurse=true')
assert file in call('userdata?recurse=true')
assert draft in call('userdata?recurse=true')
names=[it['path'] for it in call('v2/userdata')]
assert 'workflows' in names and not set(names).intersection(['cache','logs','temp','models','data'])
assert file in [f['path'] for f in call('v2/userdata?path=workflows%2FUnterordner')]
to='workflows/Unterordner/Moved.json'
assert call('userdata/'+q(file)+'/move/'+q(to),{})['path']==to
assert (root/to).exists() and not (root/file).exists()
call('userdata/'+q(to),raw=True,method='DELETE')
assert not (root/to).exists()
call('settings',{'Comfy.MyTest':True},raw=True)
assert json.loads((root/'session/comfy.settings.json').read_bytes())['Comfy.MyTest']
assert call('settings')['Comfy.MyTest']
# The editor defaults to English without rewriting the user's settings.
saved=json.loads((root/'session/comfy.settings.json').read_bytes())
assert call('settings')['Comfy.Locale']==saved.get('Comfy.Locale', 'en')
assert call('settings/Comfy.Locale')==saved.get('Comfy.Locale', 'en')
call('settings/Comfy.Locale','fr',raw=True)
assert call('settings')['Comfy.Locale']=='fr' and call('settings/Comfy.Locale')=='fr'
image=next((base/'input').glob('*.png'))
assert len(call('sdmlx/image-browser/thumbnail?type=input&filename='+q(image.name),raw=True))>32
assert any(f.is_file() for f in (root/'cache/thumbnails').rglob('*'))
print('OK nested workflow CRUD, root and subfolder listings, draft round trip, settings and thumbnails')
