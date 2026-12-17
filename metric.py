"""In-domain supervised dense retrieval with hard negatives and category supervision."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from dataset import CACHE, load, seed, split, export

class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256,384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.1),nn.Linear(384,256))
        self.cat = nn.Linear(256,500)
    def forward(self,x):
        return F.normalize(x + .5*self.net(x),dim=-1)

def fit(q,d,negatives,y,cat,indices):
    qt,dt=Tower(),Tower()
    opt=torch.optim.AdamW(list(qt.parameters())+list(dt.parameters()),lr=.001,weight_decay=.02)
    rng=np.random.default_rng(42)
    for epoch in range(12):
        for batch in np.array_split(rng.permutation(indices),int(np.ceil(len(indices)/128))):
            hard=negatives[batch[:,None],rng.integers(0,80,size=(len(batch),12))]
            hard=np.where(hard==y[batch,None],negatives[batch,-1:],hard)
            pos=dt(d[y[batch]])
            a=qt(q[batch])
            b=dt(d[hard.reshape(-1)]).reshape(len(batch),12,-1)
            logits=30*a@pos.T
            extra=30*torch.einsum('bd,bhd->bh',a,b)
            extra=extra.masked_fill(torch.from_numpy(hard==y[batch,None]),-100)
            loss=F.cross_entropy(torch.cat([logits,extra],1),torch.arange(len(batch)))
            loss+=.16*(F.cross_entropy(qt.cat(a),cat[batch])+F.cross_entropy(dt.cat(pos),cat[batch]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch in (3,7,11): print("metric epoch",epoch+1,round(loss.item(),4),flush=True)
    qt.eval();dt.eval()
    with torch.no_grad():
        qv=torch.cat([qt(x) for x in q.split(512)])
        dv=torch.cat([dt(x) for x in d.split(512)])
        qc=F.normalize(torch.softmax(qt.cat(qv),dim=1))
        dc=F.normalize(torch.softmax(dt.cat(dv),dim=1))
    return qv,dv,qc,dc

def main():
    seed()
    catalog,rows,y=load()
    tr,va=split(y)
    cats=torch.tensor(np.unique([r['category_path'] for r in rows[:len(y)]],return_inverse=True)[1])
    z=np.load(CACHE/'vectors.npz')
    q,d=torch.from_numpy(z['q']),torch.from_numpy(z['d'])
    negatives=np.load(CACHE/'candidates.npy')
    # Cross-fit rankings and pair scores for training queries.
    idx=np.empty((len(q),100),np.int32);scores=np.empty_like(idx,dtype='f')
    qout=np.empty((len(q),256),'f');cout=np.empty((len(q),500),'f')
    dc_all=[]
    masks=np.full(len(q),2,np.int8)
    for fold in range(3):
        a,b=np.array_split(tr,2)
        learn,apply=[(b,a),(a,b),(tr,np.concatenate([va,np.arange(len(y),len(q))]))][fold]
        qv,dv,qc,dc=fit(q,d,negatives,y,cats,learn)
        dc_all.append((dv.numpy(),dc.numpy()))
        masks[apply]=fold
        qout[apply]=qv[apply].numpy()
        cout[apply]=qc[apply].numpy()
        for j in range(0,len(apply),256):
            ids=apply[j:j+256]
            v,k=(qv[ids]@dv.T).topk(100,dim=1)
            idx[ids]=k.numpy();scores[ids]=v.numpy()
        print('fold',fold,'done',flush=True)
    export('metric',idx,catalog,rows,y)
    np.savez(CACHE/'metric',idx=idx,scores=scores)
    np.savez(CACHE/'metric_vectors',q=qout,qc=cout,d=np.stack([x[0] for x in dc_all]),dc=np.stack([x[1] for x in dc_all]),fold=masks)

if __name__=='__main__':main()
