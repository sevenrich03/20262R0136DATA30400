"""Shared loader. Only the four public course files are used as data."""
import os,sys,random,time,hashlib,re,json,zipfile,html,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
ARCHIVE=Path(os.environ.get("RELEASE",str(ROOT.parent/"project_release.zip"))).resolve()
SEED=42
os.environ.setdefault('TOKENIZERS_PARALLELISM','true')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('RAYON_NUM_THREADS','5')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
random.seed(SEED)
np.random.seed(SEED)
T0=time.monotonic()
def log(*a): print(round(time.monotonic()-T0,1),*a,flush=True)
def seed_cuda():
    import torch
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32=True
def load():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()=='a0be0faad4ec2d5a40a58974ef8d439606faf49b5ca09e597fbc2f538c85b318'
    with zipfile.ZipFile(ARCHIVE) as z:
        cat,tr,te=[json.loads(z.read('project_release/'+s+'.json')) for s in ['catalog','train_gold','test_queries']]
    assert (len(cat),len(tr),len(te))==(50000,20000,19858)
    ids={x['item_id']:i for i,x in enumerate(cat)}
    y=np.array([ids[r['item_id']] for r in tr],np.int32)
    assert len(np.unique(y))==len(tr) and len(ids)==len(cat) and all(len(x['reviews'])==5 for x in tr+te)
    return cat,tr,te,y
def clean(s):
    return ' '.join(re.sub(r'<[^>]+>', ' ',html.unescape(s or '')).split())
def split():
    order=np.random.default_rng(SEED).permutation(20000)
    return order[6000:],order[1800:6000],order[:1800]
def rvperm():
    rng=np.random.default_rng(2026)
    return np.array([rng.permutation(5) for _ in range(39858)])
def recall(A,y,ks=(1,10,40,160)):
    return ' '.join(f'R{k}={np.mean((A[:,:k]==y[:,None]).any(1)):.5f}' for k in ks if k<=A.shape[1])
def writez(path,**kw):
    f=Path(str(path)+'.tmp')
    with f.open('wb') as h: np.savez(h,**kw)
    f.replace(path)
def writearr(path,arr):
    f=Path(str(path)+'.tmp')
    with f.open('wb') as h: np.save(h,arr)
    f.replace(path)
