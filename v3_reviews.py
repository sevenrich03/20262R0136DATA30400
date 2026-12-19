"""Retrieve with separate review vectors and a permutation-invariant learned attention pool."""
from layout import *
import torch,pickle
from torch.nn import functional as F
from transformers import AutoModel
seed_cuda()
cat,tr,te,y=load()
ft,dev,vt=split()
part=sys.argv[1];full=part=='full'
assert part in ('split','full')
pool=np.arange(20000) if full else ft
U=Path('v3');U.mkdir(exist_ok=True)
name='sentence-transformers/msmarco-MiniLM-L6-cos-v5'
rev='14ca9be4bbcf1402eac0f43a2e2ccb6e0f994ba3'
base=AutoModel.from_pretrained(name,revision=rev,use_safetensors=True).cuda()
dim=base.config.hidden_size
def head(out):return torch.nn.Sequential(torch.nn.Linear(dim,160),torch.nn.GELU(),torch.nn.Linear(160,out)).cuda()
trust=head(1)
from sklearn.preprocessing import LabelEncoder
catlabels=LabelEncoder().fit_transform([str(t['category_path']) for t in tr])
classify=torch.nn.Linear(dim,500,device='cuda')
with open('tok_e5.pkl','rb') as f: docs,reviews=pickle.load(f)
def bounded(data,length):
    x=np.zeros((len(data),length),'i')
    size=np.array([min(len(t),length) for t in data])
    for j,(t,n) in enumerate(zip(data,size)):x[j,:n]=t[:n]
    return torch.as_tensor(x,device='cuda'),torch.as_tensor(size,device='cuda')
def t(v):return torch.as_tensor(v,dtype=torch.long,device='cuda')
R,L=bounded(reviews,400)
D,K=bounded(docs,184)
def windows(ids,width,aug=False,doc=False,last=False):
    source,size=(D,K) if doc else (R,L)
    lengths=size[ids]
    if aug and not doc:
        pos=((lengths-width+2).clamp(min=0)*torch.rand(len(ids),device='cuda')).long()
        pos=torch.where(torch.rand(len(ids),device='cuda')<.58,0,pos)
    elif last:
        pos=(lengths-width+2).clamp(min=0)
    else:pos=torch.zeros_like(lengths)
    ix=(pos[:,None]+torch.arange(width-2,device='cuda')).clamp(max=source.size(1)-1)
    x=torch.zeros((len(ids),width),device='cuda',dtype=torch.long)
    x[:,0]=101;x[:,1:-1]=source[ids[:,None],ix].long()
    x[torch.arange(len(ids),device='cuda'),(lengths-pos).clamp(max=width-2)+1]=102
    return x
def encode(ids):
    m=(ids!=0).long()
    with torch.autocast('cuda',dtype=torch.bfloat16):z=base(input_ids=ids,attention_mask=m).last_hidden_state
    return (z.float()*m[:,:,None]).sum(1)/m.sum(1,keepdims=True).clamp(min=1)
def pool_vectors(v):
    a=F.normalize(v,dim=-1)
    sims=(a@a.transpose(1,2)).mean(2,keepdims=True)
    weights=F.softmax(trust(v).clamp(-2,2)+2*sims,dim=1)
    return F.normalize((weights*a).sum(1),dim=-1),weights.squeeze(-1)
def optimize():
    zn=np.load(Path(part)/'top.npy',mmap_mode='r')
    hard=np.stack([a[a!=y[i]][:70] for i,a in enumerate(zn[:20000])])
    B=64;epochs=4;steps=epochs*math.ceil(len(pool)/B)
    opt=torch.optim.AdamW([dict(params=base.parameters(),lr=2.5e-5),dict(params=list(trust.parameters())+list(classify.parameters()),lr=7.e-4)],weight_decay=.02,fused=True)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min((s+1)/(steps*.085),max(.06,(steps-s)/(steps*.915))))
    for ep in range(epochs):
        base.train();losses=[];ids=np.random.permutation(pool)
        for step,sl in enumerate(chunk(ids,B)):
            u=ids[sl]
            nrev=3 if step%3!=1 else 5
            sub=np.argsort(np.random.random((len(u),5)),axis=1)[:,:nrev]
            text=t((5*u[:,None]+sub).ravel())
            neg=hard[u,np.random.randint([55,22,12,8][ep],size=len(u))]
            neg=np.setdiff1d(neg,y[u])
            vv=encode(windows(text,88,True)).reshape(len(u),nrev,-1)
            doc=encode(windows(t(np.r_[y[u],neg]),128,doc=True))
            d=F.normalize(doc,dim=-1)
            a,w=pool_vectors(vv)
            s=(a@d.T)*34
            lab=torch.arange(len(u),device='cuda')
            solo=F.normalize(vv.flatten(0,1),dim=-1)@d.T*27
            cats=t(catlabels[u])
            loss=F.cross_entropy(s,lab)+.38*F.cross_entropy(s[:,:len(u)].T,lab)
            loss+=.24*F.cross_entropy(solo,lab.repeat_interleave(nrev))
            loss+=.065*(F.cross_entropy(classify(vv.mean(1)),cats)+F.cross_entropy(classify(doc[:len(u)]),cats))
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(),1.)
            opt.step();sched.step();losses.append(float(loss.detach()))
            if step%120==0:log('review training',part,ep+1,step,round(np.mean(losses),4))
    torch.save((base.state_dict(),trust.state_dict(),classify.state_dict()),U/(part+'_sets.pt'))
ck=U/(part+'_sets.pt')
if ck.exists():
    b,q,d=torch.load(ck,map_location='cuda',weights_only=True)
    base.load_state_dict(b);trust.load_state_dict(q);classify.load_state_dict(d)
else:optimize()
base.eval()
@torch.no_grad()
def index():
    docs=[encode(windows(t(np.arange(s.start,s.stop)),160,doc=True)) for s in chunk(range(len(cat)),384)]
    docs=torch.cat(docs)
    d=F.normalize(docs,dim=-1)
    pc=classify(docs).softmax(1)
    log('document index',d.shape)
    for key in (['full'] if full else ['split','blind']):
        ids,_,A,_,_=layout(key)
        c=np.load(Path(key)/'short.npy')[:,:64]
        ids=ids[:len(c)];cols=A[:len(c),A[0]>=0]
        allres=[]
        for j,sl in enumerate(chunk(ids,96)):
            m=len(ids[sl]);num=cols.shape[1]
            rows=t((5*ids[sl,None]+cols[sl]).ravel())
            v=encode(windows(rows,128)).view(m,num,-1)
            tail=encode(windows(rows,128,last=True)).view(m,num,-1)
            m1,w=pool_vectors(v);m2,_=pool_vectors(tail)
            target=t(c[sl])
            c1=d[target]
            h=(F.normalize(v,dim=-1)@c1.transpose(1,2))
            g=(F.normalize(tail,dim=-1)@c1.transpose(1,2))
            p0=classify(v.mean(1)).softmax(1)
            prob=(p0[:,None,:].sqrt()*pc[target].sqrt()).sum(2)
            v0=(m1[:,None,:]*c1).sum(2)
            v1=(m2[:,None,:]*c1).sum(2)
            out=torch.stack((v0,v1,h.mean(1),h.amax(1),h.amin(1),torch.maximum(h,g).mean(1),
                (w[:,:,None]*torch.maximum(h,g)).sum(1),prob),-1)
            allres.append(out.cpu().numpy())
            if j%90==0:log('review scoring',key,sl.stop,len(c))
        result=np.concatenate(allres)
        assert np.isfinite(result).all()
        writearr(U/(key+'_sets.npy'),result)
        log('sets ready',key,result.shape)
index()
