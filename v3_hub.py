"""Local scaling against other queries inside each independent set only."""
from v2_correct import *
import torch
import torch.nn.functional as F
U=Path('v3');U.mkdir(exist_ok=True)
seed_cuda()
def normgpu(v):return F.normalize(torch.tensor(np.array(v,dtype='f'),device='cuda'),dim=-1)
def compare(Q,D,C):
    # Scale the reverse search with cohort size. All items are scored.
    m=len(Q)
    k=max(5,round(m/450.))
    r=max(15,round(m/130.))
    L=[]
    for sl in chunk(range(len(D)),1536):
        score=D[sl]@Q.T
        top=score.topk(r+1,1).values
        L.append(torch.stack([top[:,0],top[:,1],top[:,2],top[:,k],top[:,r],
                              top[:,1:k+1].mean(1),top[:,2:r+1].mean(1),score.mean(1),score.std(1)],-1))
    ref=torch.cat(L,0)
    idx=torch.as_tensor(C,device='cuda',dtype=torch.long)
    clean=torch.cat([(Q[s,None,:]*D[idx[s]]).sum(-1) for s in chunk(range(m),96)])
    h=ref[idx]
    rival=torch.where(clean>=h[:,:,0]-.0007,h[:,:,1],h[:,:,0])
    stats=torch.stack([clean,clean-rival,clean-h[:,:,3],clean-h[:,:,4],clean-h[:,:,5],clean-h[:,:,6],
                     (clean-h[:,:,7])/h[:,:,8].clamp(min=.01),(clean-h[:,:,4])/(rival-h[:,:,4]).clamp(min=.025)],-1)
    return stats.cpu().numpy()
def score(key):
    P='split' if key in ('dev','hold') else key
    model='split' if P!='full' else 'full'
    sl={'dev':slice(0,4200),'hold':slice(4200,6000)}.get(key,slice(None))
    ix=layout(P)[0][sl]
    if key=='dev':assert np.array_equal(ix,dev)
    if key in ('hold','blind'):assert np.array_equal(ix,val)
    if key=='full':assert len(ix)==19858 and ix.min()>=20000
    path=Path(P)
    c=np.load(path/'short.npy')[sl,:64]
    def loadfile(f):return np.load(f,mmap_mode='r')
    d=normgpu(loadfile(path/'doc.npy'))
    q=normgpu(loadfile(path/'q3.npy')[sl] if P=='split' else loadfile(path/'group.npy')[ix])
    slots=layout(P)[2][sl]
    raw=loadfile(path/'single.npy').reshape(-1,5,768)
    a=normgpu(raw[ix[:,None],slots[:,slots[0]>=0]].mean(1,dtype='f'))
    hx=V/('hard_'+model)
    h=normgpu(loadfile(hx/(P+'.npy'))[sl])
    dh=normgpu(loadfile(hx/'products.npy'))
    out=[]
    for t,(Q,D) in enumerate([(q,d),(a,d),(h,dh)]):
        assert len(Q)==len(c) and len(D)==50000
        out.append(compare(Q,D,c))
        log('reverse',key,t,len(Q))
    z=np.concatenate(out,axis=-1)
    assert np.isfinite(z).all()
    writearr(U/(key+'_reverse.npy'),z)
for k in sys.argv[1:]:score(k)
