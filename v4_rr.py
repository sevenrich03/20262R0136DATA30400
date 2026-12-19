"""Learn to distinguish two disjoint sets of product reviews from hard impostors."""
from layout import *
import torch,pickle
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification
seed_cuda()
cat,tr,te,y=load()
ft,dev,vt=split()
part=sys.argv[1]
assert part in ['full','split']
full=part=='full'
pool=np.arange(len(tr)) if full else ft
root=Path('v4');root.mkdir(exist_ok=True)
def T(a):return torch.as_tensor(a,dtype=torch.long,device='cuda')
with open('tok_e5.pkl','rb') as f:_,reviews=pickle.load(f)
M=288
R=np.zeros((len(reviews),M),'i')
for i,r in enumerate(reviews):R[i,:min(M,len(r))]=r[:M]
R=T(R)
fq=torch.bincount(R.flatten(),minlength=30522)
idf=(200000./(1+fq.float())).log().clamp(.1,9)/7
idf[:104]=0
idf[999:1037]=0
model=AutoModelForSequenceClassification.from_pretrained('cross-encoder/ms-marco-MiniLM-L6-v2',
    revision='233902d25c440f23af6f7d6e94d2946bac0bee0a',use_safetensors=True).cuda()
def window(A,B,w,train):
    # For each review, retain a span with support from the opposite review set.
    seen=torch.zeros((len(A),len(idf)),device='cuda',dtype=torch.bool)
    seen.scatter_(1,B.flatten(1),True)
    x=idf[A]*(.18+seen[torch.arange(len(A),device='cuda')[:,None,None],A].float()*1.6)+.012*(A!=0)
    cs=F.pad(x.cumsum(-1),(1,0))
    wgt=cs[:,:,w:]-cs[:,:,:-w]
    wgt[:,:,0]+=.36
    start=wgt.argmax(2)
    if train:start=torch.where(torch.rand_like(start,dtype=torch.float)<.3,0,start)
    words=A.gather(2,start[:,:,None]+torch.arange(w,device='cuda'))
    return torch.cat((words,torch.full_like(words[:,:,:1],102)),-1).flatten(1)
def score(i,j,a,b,w,train=False):
    left=R[T(i)[:,None]*5+T(a)]
    right=R[T(j)[:,None]*5+T(b)]
    u=window(left,right,w,train)
    v=window(right,left,w,train)
    x=torch.cat((torch.full_like(u[:,:1],101),u,v),1)
    pos=x.ne(0)
    idx=(pos.long().cumsum(1)-1).masked_fill(~pos,x.size(1))
    ids=F.pad(x*0,(0,1)).scatter_(1,idx,x)[:,:-1]
    typ=(torch.arange(ids.shape[1],device='cuda')[None,:]>u.ne(0).sum(1,keepdims=True)).long()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return model(input_ids=ids,attention_mask=ids.ne(0).long(),token_type_ids=typ).logits[:,0].float()
def train():
    s=np.load(Path(part)/'single.npy',mmap_mode='r').reshape(-1,5,768)
    v=F.normalize(torch.tensor(s[pool].mean(1,dtype='f'),device='cuda'),dim=-1)
    d=F.normalize(torch.tensor(np.load(Path(part)/'doc.npy')[y[pool]].astype('f'),device='cuda'),dim=-1)
    knn=[]
    for sl in chunk(pool,256):
        x=.66*(v[sl]@v.T)+.20*(v[sl]@d.T)+.14*(d[sl]@d.T)
        x[torch.arange(sl.stop-sl.start),torch.arange(sl.start,sl.stop)]=-99.
        knn.append(x.topk(64).indices.cpu().numpy())
    hard=pool[np.concatenate(knn)]
    assert not (hard==pool[:,None]).any()
    steps=3*math.ceil(len(pool)/32)
    opt=torch.optim.AdamW(model.parameters(),lr=1.8e-5,weight_decay=.012,fused=True)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/(.08*steps),max(.06,(steps-k)/(.92*steps))))
    for ep in range(3):
        order=np.random.permutation(len(pool))
        model.train();losses=[]
        for step,sl in enumerate(chunk(order,32)):
            t=order[sl];n=len(t);q=pool[t]
            neg=np.stack([hard[t,np.random.randint(lo,hi,n)] for lo,hi in [(0,4-ep),(4,14-2*ep),(14,64-9*ep)]],1)
            pi=np.argsort(np.random.random((n,5)),1)
            a=np.repeat(pi[:,:3],4,axis=0)
            b=np.argsort(np.random.random((n*4,5)),1)[:,:2].copy()
            b[::4]=pi[:,3:]
            z=score(np.repeat(q,4),np.column_stack((q,neg)).ravel(),a,b,40,True).reshape(n,4)
            target=torch.zeros(n,device='cuda',dtype=torch.long)
            # Also anchor absolute scores for queries with no compatible references.
            loss=F.cross_entropy(z,target)+.35*F.binary_cross_entropy_with_logits(z,F.one_hot(target,4).float())
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();sched.step();losses.append(float(loss.detach()))
            if step%150==0:log('review comparison',part,ep+1,step,round(np.mean(losses),4))
        log('epoch complete',ep+1,round(np.mean(losses),4))
    torch.save(model.state_dict(),ck.with_suffix('.tmp'))
    ck.with_suffix('.tmp').replace(ck)
ck=root/(part+'_rr.pt')
if ck.exists():model.load_state_dict(torch.load(ck,weights_only=True,map_location='cuda'))
else:train()
model.eval()
@torch.no_grad()
def infer(key):
    I,J,A,B,active=layout(key)
    c=np.load(Path(key)/'short.npy')[:,:64]
    lookup=np.full(50000,-1,'i');lookup[y[active]]=np.flatnonzero(active)
    ref=lookup[c]
    u,v=np.where(ref>=0)
    ids=I[u];pairs=ref[u,v]
    aa=A[u,:3] if key=='split' else A[u]
    bb=B[pairs,:2] if key=='split' else B[pairs]
    w=40 if key=='split' else 30
    if key=='split':
        pos=np.where(ids==pairs)[0]
        assert not (aa[pos,:,None]==bb[pos,None,:]).any()
    z=np.zeros(c.shape,'f')
    for j,sl in enumerate(chunk(u,224)):
        z[u[sl],v[sl]]=score(ids[sl],pairs[sl],aa[sl],bb[sl],w).cpu().numpy()
        if j%350==0:log('compare',key,sl.stop,len(u))
    assert np.isfinite(z).all()
    writearr(root/(key+'_rr.npy'),z)
    log('rr complete',key,len(u),np.round(np.percentile(z[u,v],[20,50,90,99]),3).tolist())
for key in (['full'] if full else ['split','blind']):infer(key)
