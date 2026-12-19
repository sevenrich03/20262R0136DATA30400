"""Regenerate the final CSV from the fixed pre-calibration candidate scores on CPU."""
import numpy as np
import argparse,hashlib,json,csv
from pathlib import Path
def adjust(c,s,method,power):
    if method=='none':return s
    w=np.exp(np.clip(s-s.max(1,keepdims=True),-50,0))
    def col(v):return np.bincount(c.ravel(),weights=v.ravel(),minlength=50000)[c]
    adj=np.ones_like(w)
    if method=='ds':
        p=w/w.sum(1,keepdims=True);adj=1/(.025+col(p))
    elif method=='bp':
        for _ in range(5):
            p=w*adj
            ratio=w/(.004+np.maximum(0,p.sum(1,keepdims=True)-p))
            adj=1/(1+np.maximum(0,col(ratio)-ratio))
    elif method=='cap':
        for _ in range(5):
            p=w*adj;p/=(p.sum(1,keepdims=True)+1e-12)
            adj=adj/np.maximum(1,col(p))
    else:raise ValueError(method)
    return s+power*np.log(np.maximum(adj,1e-12))
def replay(archive,out):
    with np.load(archive,allow_pickle=False) as a:
        cfg=json.loads(a['info'].item())
        c=a['candidate'].astype('i');s=a['logit']
        queries=a['query'];items=a['catalog']
    assert c.shape==s.shape==(19858,64) and len(queries)==len(set(queries))==19858
    assert np.isfinite(s).all() and len(items)==len(set(items))==50000
    assert c.min()>=0 and c.max()<len(items)
    m=adjust(c,s,cfg['method'],cfg['power'])
    ids=np.take_along_axis(c,np.argsort(-m,axis=1,kind='stable')[:,:10],axis=1)
    assert all(len(set(g))==10 for g in ids)
    tmp=out.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow(['query_id',*[f'item_id_{k}' for k in range(1,11)]])
        wr.writerows([[q,*items[row]] for q,row in zip(queries,ids)])
    digest=hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest!=cfg['sha256']:raise ValueError('replay hash mismatch')
    tmp.replace(out);print('Verified',digest,out,flush=True)
    return digest
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path('scores.npz'))
    p.add_argument('--output',type=Path,default=Path('2022320074_final.csv'))
    a=p.parse_args();replay(a.archive,a.output)
