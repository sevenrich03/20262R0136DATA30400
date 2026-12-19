"""Bidirectional token matching with catalog-hard negatives and variable review subsets."""
from layout import *
import torch,pickle
import torch.nn.functional as F
from transformers import AutoTokenizer,AutoModel
seed_cuda()
part=sys.argv[1];P=Path(part);full=part=='full'
cat,tr,te,y=load()
ft,rt,vt=split()
I,J,A,B,active=layout(part)
runidx=np.arange(20000) if full else ft
model_id='sentence-transformers/msmarco-MiniLM-L6-cos-v5'
rev='14ca9be4bbcf1402eac0f43a2e2ccb6e0f994ba3'
tok=AutoTokenizer.from_pretrained(model_id,revision=rev)
base=AutoModel.from_pretrained(model_id,revision=rev,use_safetensors=True).cuda()
assert tok.get_vocab()==AutoTokenizer.from_pretrained('intfloat/e5-base-unsupervised',revision='6003a5b7ce770b0549203e41115b9fc683f16dad').get_vocab()
with open('tok_e5.pkl','rb') as f: docs,revs=pickle.load(f)
with torch.no_grad():
    idf=np.zeros(len(tok),np.float32)
    for d in docs:idf[list(set(d[:144]))]+=1
idf=torch.tensor(np.clip(np.log((50001.)/(idf+1))/6,.15,1.15),device='cuda',dtype=torch.float)
idf[:104]=0
for j in ['.',',','!','?','-',':',';',"'","(",")","[","]","/","&"]:idf[tok.convert_tokens_to_ids([j])[0]]=0
proj=torch.nn.Linear(base.config.hidden_size,96,bias=False,device='cuda')
def tensor(rows,w):
    ids=np.zeros((len(rows),w),np.int32)
    for j,row in enumerate(rows):ids[j,:min(w,len(row))]=row[:w]
    return torch.from_numpy(ids).cuda().long()
def buildquery(ids,w=224,aug=False,three=False):
    q=[]
    for i in ids:
        order=list(range(5)) if not three else list(rvperm_fixed[i,:3])
        if aug:random.shuffle(order)
        n=w-1-len(order)
        sizes=[0]*len(order)
        allr=[revs[5*i+j] for j in order]
        for c,j in enumerate(sorted(range(len(order)),key=lambda j:len(allr[j]))):
            b=min(len(allr[j]),n//(len(order)-c));n-=b;sizes[j]=b
        row=[101]
        for r,b in zip(allr,sizes):
            a=random.randint(0,len(r)-b) if aug and random.random()<.35 else 0
            row.extend(r[a:a+b]);row.append(102)
        q.append(row)
    return tensor(q,w)
rvperm_fixed=rvperm()
D=tensor([[101]+d[:110]+[102] for d in docs],112)
def encode(X):
    valid=X.ne(0)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=base(X,attention_mask=valid.long()).last_hidden_state
        h=proj(z)
    w=idf[X]
    w[:,0]=.4
    g=F.normalize((z.float()*valid.unsqueeze(-1)).sum(1),dim=-1)
    h=F.normalize(h.float(),dim=-1).bfloat16()
    return h,w/w.sum(1,keepdim=True).clamp_min(.01),g
def score(hq,hd):
    a,aw,g=hq;b,bw,j=hd
    pair=torch.einsum('ild,jmd->ijlm',a,b)
    pair=pair.masked_fill((aw[:,None,:,None]==0)|(bw[None,:,None,:]==0),-1.5)
    left=(pair.max(-1).values.float()*aw[:,None,:]).sum(-1)
    right=(pair.max(-2).values.float()*bw[None,:,:]).sum(-1)
    return (left+right)*33+(g@j.T)*16
def fit():
    BATCH=32;epochs=3
    top=np.load(P/'top.npy')[:20000]
    hard=np.array([a[a!=y[i]][:40] for i,a in enumerate(top)])
    opt=torch.optim.AdamW([{'params':base.parameters(),'lr':2.8e-5},{'params':proj.parameters(),'lr':2.5e-4}],weight_decay=.01,fused=True)
    total=epochs*math.ceil(len(runidx)/BATCH)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda t:min((1+t)/(.075*total),max(.08,1-t/total)))
    for ep in range(epochs):
        base.train();order=np.random.permutation(runidx)
        losses=[]
        for j,sl in enumerate(chunk(order,BATCH)):
            u=order[sl]
            neg=hard[u,np.random.randint(0,[20,10,6][ep],size=len(u))]
            neg=np.setdiff1d(neg,y[u])
            q=encode(buildquery(u,192,True))
            d=encode(D[np.r_[y[u],neg]])
            m=score(q,d)
            t=torch.arange(len(u),device='cuda')
            loss=F.cross_entropy(m,t)+.25*F.cross_entropy(m[:,:len(u)].T,t)
            opt.zero_grad(set_to_none=True)
            loss.backward();torch.nn.utils.clip_grad_norm_(list(base.parameters())+list(proj.parameters()),1)
            opt.step();sched.step();losses.append(float(loss.detach()))
            if j%200==0:log('late',ep,j,'loss',round(np.mean(losses),4),'GB',round(torch.cuda.max_memory_allocated()/1e9,2))
        log('late epoch',ep+1,'end',round(np.mean(losses),5))
    torch.save((base.state_dict(),proj.state_dict()),P/'late_tmp.pt')
    (P/'late_tmp.pt').replace(P/'late.pt')
@torch.no_grad()
def predict(path,rows,three=False):
    base.eval()
    c=np.load(path/'short.npy')[:,:64]
    assert len(c)==len(rows)
    dt=[encode(D[s]) for s in chunk(range(len(D)),320)]
    h,w,j=[torch.cat(v) for v in zip(*dt)]
    del dt
    log('token index',path,h.shape)
    vs=[]
    for step,s in enumerate(chunk(rows,48)):
        a,aw,g=encode(buildquery(rows[s],256,False,three))
        idx=torch.as_tensor(c[s],device='cuda',dtype=torch.long)
        b=h[idx];bw=w[idx]
        r=torch.matmul(a[:,None,:,:],b.transpose(2,3))
        r.masked_fill_((aw[:,None,:,None]==0)|(bw[:,:,None,:]==0),-1.5)
        qd=(r.amax(-1).float()*aw[:,None,:]).sum(-1)
        dq=(r.amax(-2).float()*bw).sum(-1)
        glob=(g[:,None]*j[idx]).sum(-1)
        vs.append(torch.stack([qd,dq,glob],dim=-1).cpu().numpy())
        if step%100==0:log('late scored',s.stop,'/',len(rows))
    out=np.concatenate(vs)
    assert np.isfinite(out).all()
    writearr(path/'late_scores.npy',out)
    log('late ready',path,out.shape)
if not (P/'late.pt').exists():fit()
else:
    state=torch.load(P/'late.pt',map_location='cuda',weights_only=True)
    base.load_state_dict(state[0]);proj.load_state_dict(state[1]);del state
if (P/'short.npy').exists():
    predict(P,I if full else I[:6000],not full)
    if not full:predict(Path('blind'),vt)
log('LATE_DONE')
