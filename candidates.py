"""Generate candidates over all 50,000 items. No row or item-ID features."""
from layout import *
import torch
import torch.nn.functional as F
seed_cuda()
part=sys.argv[1];full=part in ('blind','full')
P=Path(part)
cat,tr,te,y=load()
I,J,A,B,active=layout(part)
n=6000 if part=='split' else len(I)
I=I[:n];A=A[:n]
qids=np.arange(len(I))
def ar(key):return np.load(P/(key+'.npy'),mmap_mode='r')
def tens(x):return torch.as_tensor(np.array(x),device='cuda')
def zn(x):return F.normalize(x.float(),dim=-1)
def take(v,idx):return v.gather(1,idx)
def lookup(ids,block=128):
    return tens(ids).long()
D=tens(ar('doc')).float()
Q=tens(ar('group')[I] if full else ar('q3')).float()
single=ar('single').reshape(-1,5,768)
na=int((A[0]>=0).sum());nb=int((B[0]>=0).sum())
R=tens(single[I[:,None],A[:,:na]])
T=tens(single[J[:,None],B[:,:nb]])
U=zn(R.mean(1));V=zn(T.mean(1))
inv=np.full(len(cat),-1,int);inv[y[active]]=np.where(active)[0]
refmap=tens(inv)
Y=tens(y).long()
assert D.shape==(50000,768)
log('catalog size',D.shape,'queries',Q.shape,'active reviewers',active.sum())
lx=getlex(part,'word')[:n]
bm=getlex(part,'bm')[:n]
rlex=np.load(P/'rev.npy') if part in ('blind','folda','foldb') else np.load('lex/rev_'+('test' if full else 'dev')+'.npy')
CP=[];FX=[]
for sl in chunk(qids,96):
    q,u,r=Q[sl],U[sl],R[sl]
    d=q@D.T
    m=u@D.T
    v=u@V.T
    v[:,~tens(active)]=-100
    a=d.topk(220,1).indices
    b=m.topk(120,1).indices
    c=v.topk(90,1).indices
    lists=[(a,2.9),(b,1.35),(lookup(lx[sl][:,:140]),1.15),(lookup(bm[sl]),.35),(Y[c],.75),(Y[lookup(rlex[sl])],.5)]
    s=torch.zeros_like(d)
    for L,w in lists:s.scatter_add_(1,L,(w/(18+torch.arange(1,1+L.shape[1],device='cuda',dtype=torch.float))).expand(L.shape))
    ix=s.topk(160,1).indices
    fs=[take(s,ix)]
    for L,w in lists:
        temp=torch.zeros_like(s)
        temp.scatter_(1,L,(1/(2+torch.arange(L.shape[1],device='cuda',dtype=torch.float))).expand(L.shape))
        fs.append(take(temp,ix))
    for e in [d,m]:
        e1=take(e,ix)
        es=e.topk(40,1).values
        fs.extend([e1,e1-es[:,0:1],e1-es[:,9:10],(e1-es[:,39:40])/(es[:,0:1]-es[:,39:40]).clamp(min=.002)])
    big=D[ix].half()
    sim=(r@big.transpose(1,2)).transpose(1,2).float()
    base=(r.float()*u[:,None,:]).sum(-1)
    fs.extend([sim.mean(2),sim.amax(2),sim.amin(2),sim.std(2),sim.sort(2).values[:,:,-2],(sim-sim.amax(1,keepdim=True)).mean(2),((sim-sim.mean(1,keepdim=True))/(sim.std(1,keepdim=True)+.001)).mean(2), (sim*base[:,None,:]).mean(2)])
    rid=refmap[ix]
    exist=rid>=0
    refidx=rid.clamp_min(0)
    v1=take(v,refidx)
    vals=v.topk(21,1).values
    rel=(v1-vals[:,5:6])
    vf=[v1,rel,v1-vals[:,0:1],v1-vals[:,20:21],(v1-vals[:,20:21])/(vals[:,0:1]-vals[:,20:21]).clamp(min=.001)]
    refs=T[refidx]
    match=(r[:,None,:,:]@refs.transpose(2,3)).float()
    vf.extend([match.mean((2,3)),match.amax((2,3)),match.std((2,3)),match.amax(2).mean(2),match.amax(3).mean(2),match.amax(3).amin(2),match.amax(2).amin(2)])
    fs.extend([torch.where(exist,x,0.) for x in vf])
    CP.append(ix.cpu().numpy().astype('i'))
    FX.append(torch.stack(fs,dim=-1).cpu().numpy())
C=np.vstack(CP);X=np.vstack(FX)
assert np.isfinite(X).all()
if not full:log('development fusion',recall(C[:4200],y[I[:4200]]))
writearr(P/'candidates.npy',C)
writearr(P/'basic.npy',X)
log('CANDIDATES_READY',C.shape,X.shape)
