"""Contrast disjoint reviews of the same product with reviews of nearby products."""
from layout import *
import torch,pickle
from transformers import AutoModel, AutoTokenizer
import torch.nn.functional as F
seed_cuda()
cat,tr,te,y=load()
ft,dev,vt=split();part=sys.argv[1]
full=part=='full'
V=Path('v2')
train=np.arange(len(tr)) if full else ft
name='sentence-transformers/msmarco-MiniLM-L6-cos-v5'
rev='14ca9be4bbcf1402eac0f43a2e2ccb6e0f994ba3'
base=AutoModel.from_pretrained(name,revision=rev,use_safetensors=True).cuda()
with open('tok_e5.pkl','rb') as f: _,reviews=pickle.load(f)
def aslong(a):return torch.as_tensor(a,dtype=torch.long,device='cuda')
def normalize(x):return F.normalize(x.float(),dim=-1)
def pack(ids,slots,w,aug=False):
    dst=np.zeros((len(ids),w),'i')
    for j,(i,sel) in enumerate(zip(ids,slots)):
        words=[reviews[i*5+k] for k in sel if k>=0]
        budget=w-1-len(words);sz=[0]*len(words)
        for n,k in enumerate(sorted(range(len(words)),key=lambda k:len(words[k]))):
            sz[k]=min(len(words[k]),budget//(len(words)-n))
            budget-=sz[k]
        arr=[101]
        for r,m in zip(words,sz):
            a=random.randint(0,len(r)-m) if aug and random.random()<.35 else 0
            arr.extend(r[a:a+m]);arr.append(102)
        dst[j,:len(arr)]=arr
    return aslong(dst)
def encode(a):
    m=a.ne(0).long()
    with torch.autocast('cuda',dtype=torch.bfloat16):z=base(input_ids=a,attention_mask=m).last_hidden_state
    return normalize((z.float()*m[:,:,None]).sum(1))
@torch.no_grad()
def infer(ids,slots,w=192):
    base.eval()
    return torch.cat([encode(pack(ids[s],slots[s],w)) for s in chunk(ids,320)])
def fit():
    # Hard negatives are restricted to the model-fitting set.
    vec=np.load(Path(part)/'single.npy',mmap_mode='r').reshape(-1,5,768)
    v=normalize(torch.tensor(np.mean(vec[train],axis=1,dtype='f'),device='cuda'))
    knn=[]
    for sl in chunk(train,320):
        s=v[sl]@v.T
        s[torch.arange(sl.stop-sl.start),torch.arange(sl.start,sl.stop)]=-1
        knn.append(s.topk(40,dim=1).indices.cpu().numpy())
    nn=np.vstack(knn)
    assert not (nn==np.arange(len(train))[:,None]).any()
    B=112;epochs=4;steps=math.ceil(len(train)/B)*epochs
    opt=torch.optim.AdamW(base.parameters(),lr=2.4e-5,weight_decay=.015,fused=True)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min((s+1)/(steps*.09),max(.06,(steps-s)/(steps*.91))))
    for ep in range(epochs):
        base.train();idx=np.random.permutation(len(train));losses=[]
        for j,sl in enumerate(chunk(idx,B)):
            local=idx[sl]
            u=train[local]
            neg=nn[local,np.random.randint(0,[40,20,10,5][ep],size=len(local))]
            neg=np.setdiff1d(train[neg],u)
            views=np.argsort(np.random.random((len(u)+len(neg),5)),axis=1)
            a=encode(pack(u,views[:len(u),:3],160,True))
            b=encode(pack(np.r_[u,neg],views[:,3:],128,True))
            score=(a@b.T)*36
            labels=torch.arange(len(u),device='cuda')
            loss=F.cross_entropy(score,labels)+.42*F.cross_entropy(score[:,:len(u)].T,labels)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(),1.);opt.step();sched.step()
            losses.append(float(loss.detach()))
            if j%100==0:log('pair',part,ep+1,j,np.round(np.mean(losses),4))
    torch.save(base.state_dict(),V/(part+'_pair_model.pt'))
ck=V/(part+'_pair_model.pt')
if not ck.exists():fit()
else:base.load_state_dict(torch.load(ck,map_location='cuda',weights_only=True))
@torch.no_grad()
def predict(key):
    I,J,A,B,active=layout(key)
    c=np.load(Path(key)/'short.npy')[:,:64];n=len(c)
    I=I[:n];A=A[:n]
    seen=np.full(50000,-1,'i');seen[y[active]]=np.where(active)[0]
    m=seen[c]
    mixed=key=='split'
    if mixed:
        q=infer(I,A,184);d=infer(J,B,152)
    else:
        # Average several three- and two-review views at inference to limit the query-length shift.
        order=rvperm()
        def views(ids,k,width):
            v=order[ids]
            return torch.stack([infer(ids,np.roll(v,j,axis=1)[:,:k],width) for j in [0,2,4]])
        q=views(I,3,184).mean(0)
        d=views(J,2,152).mean(0)
    enabled=torch.tensor(active,device='cuda')
    result=[]
    for sl in chunk(range(n),384):
        raw=q[sl]@d.T
        co=normalize(q[sl])@normalize(d).T
        raw[:,~enabled]=-2;co[:,~enabled]=-2
        idx=aslong(np.maximum(m[sl],0))
        keep=aslong(m[sl]>=0)
        top=raw.topk(80,1).values
        r=raw.gather(1,idx)
        best=co.topk(20,1).values
        t=co.gather(1,idx)
        z=36*(r-top[:,9:10])
        cols=[z,36*(r-top[:,:1]),36*(t-best[:,9:10]),(r-top[:,39:40])/(top[:,:1]-top[:,39:40]).clamp(min=.015),keep]
        result.append((torch.stack(cols,-1)*keep[...,None]).cpu().numpy())
    a=np.vstack(result)
    assert np.isfinite(a).all()
    writearr(V/(key+'_pair.npy'),a)
    if mixed:
        i=np.arange(1,4200,2)
        p=c[i,np.argmax(np.where(m[i]>=0,a[i,:,0],-1e4),axis=1)]
        log('pair dev matched-reference top1',np.round((p==y[dev[i]]).mean(),5))
    log('pair prediction',key,a.shape)
for k in (['full'] if full else ['split','blind']): predict(k)
