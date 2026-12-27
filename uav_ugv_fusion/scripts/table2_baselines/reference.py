"""Use pinned upstream classes locally. Do not put upstream code in a delivery."""
from pathlib import Path
import ast
import hashlib

REV = 'd3432523973b8c11df71e8e85750b2cb6fbe9dbb'
ROOT = Path(__file__).resolve().parents[2]/'runtime'/'table2_where2comm'/REV
SRC = {
    'comm_modules/where2comm.py': (
        '74895a9248d8f3b71671ebc5986301e1e34376b0ddd3a25a6d0f5e41d4bec644', ('Communication',)),
    'fuse_modules/where2comm_attn.py': (
        '964232fa0cf688970e4faa8b3e65407a16ecd0819e5571ef5ad90e9d5d07a5c8',
        ('ScaledDotProductAttention','AttenFusion')),
}


def files(obtain=False):
    for name, (sha, names) in SRC.items():
        local = ROOT/name
        if obtain and not local.is_file():
            import urllib.request
            url = 'https://raw.githubusercontent.com/MediaBrain-SJTU/Where2comm/'+REV+'/opencood/models/'+name
            with urllib.request.urlopen(url,timeout=45) as response:
                body = response.read()
            if hashlib.sha256(body).hexdigest()!=sha:
                raise ValueError(url)
            local.parent.mkdir(exist_ok=True,parents=True)
            with local.open('xb') as f:
                f.write(body)
        if hashlib.sha256(local.read_bytes()).hexdigest()!=sha:
            raise ValueError(local)
        yield local, names


def modules():
    # Only the three self-contained classes are needed, not the DAIR data loaders.
    import numpy as np
    import torch
    ns = dict(torch=torch,nn=torch.nn,np=np,F=torch.nn.functional,__name__='upstream')
    for path,names in files():
        original=ast.parse(path.read_text(),filename=str(path))
        classes=[n for n in original.body if isinstance(n,ast.ClassDef) and n.name in names]
        assert tuple(c.name for c in classes)==names
        exec(compile(ast.Module(body=classes,type_ignores=[]),str(path),'exec'),ns)
    # No trainable detector/encoder is imported from the traffic dataset.
    with torch.random.fork_rng(devices=[]):
        mask=ns['Communication'](dict(thre=.01,gaussian_smooth=dict(k_size=5,c_sigma=1.)))
        attention=ns['AttenFusion'](24)
    return mask.eval(),attention.eval()


if __name__=='__main__':
    for pair in files(True):
        print(*pair)
