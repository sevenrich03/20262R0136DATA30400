"""Product-first cross-encoder. Find the distinguishing details in the entire review set, even in long reviews."""
from layout import *
import torch,pickle
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification
seed_cuda()
part=sys.argv[1]
assert part in ('split','full')
full=part=='full'
cat,tr,te,y=load()
ft,dev,vt=split()
pool=np.arange(20000) if full else ft
out=Path('v4');out.mkdir(exist_ok=True)
def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
model=AutoModelForSequenceClassification.from_pretrained('cross-encoder/ms-marco-MiniLM-L6-v2',
    revision='233902d25c440f23af6f7d6e94d2946bac0bee0a',use_safetensors=True).cuda()
with open('tok_e5.pkl','rb') as f:docs,revs=pickle.load(f)
def prepare(seq,n):
    arr=np.zeros((len(seq),n),'i')
    for j,r in enumerate(seq):arr[j,:min(len(r),n)]=r[:n]
    return T(arr)
D=prepare(docs,384);R=prepare(revs,384)
fq=torch.bincount(D.flatten(),minlength=30522)
idf=(55000./(1+fq.float())).log().clamp(0.,9)/7
idf[:104]=0;idf[999:1037]=0
idf[fq==0]=.2
# Pre-split into spans. Attend to title and store first, also drawing context from the description.
def score(i,j,columns,aug=False):
    n=len(i)
    row=torch.arange(n,device='cuda')
    d=D[T(j)]
    r=R[5*T(i)[:,None]+T(columns)]
    agree=torch.zeros((n,len(idf)),device='cuda')
    agree.scatter_(1,d,1.)
    agree.scatter_(1,d[:,:40],1.75)
    agree[:,0]=0.
    # Extract contiguous review details. A review can contribute more than one passage.
    sr=r.reshape(n,-1,32)
    x=idf[sr]
    rel=agree[row[:,None,None],sr]
    trust=(.025*(sr!=0)+.16*x+x*rel).sum(-1)
    trust[:,::12]+=.76
    if aug:trust+=torch.rand_like(trust)*1.7
    num=5 if r.size(1)==5 else 4
    order=trust.topk(num,1).indices.sort(1).values
    sel=sr[row[:,None],order]
    q=torch.cat((sel,torch.full_like(sel[:,:,:1],102)),2).flatten(1)
    # Preserve the first 64 product tokens, extract the two most relevant remaining spans.
    db=d[:,64:].view(n,-1,32)
    agree.zero_()
    agree.scatter_(1,r.flatten(1),1.)
    agree[:,0]=0.
    hits=(idf[db]*agree[row[:,None,None],db]+.018*(db!=0)).sum(-1)
    hits[:,:2]+=.65
    if aug:hits+=torch.rand_like(hits)*1.4
    top=hits.topk(2,1).indices.sort(1).values
    product=torch.cat((torch.full_like(q[:,:1],101),d[:,:64],db[row[:,None],top].flatten(1),torch.full_like(q[:,:1],102)),1)
    a=torch.cat((product,q),1)
    valid=a.ne(0)
    pos=(valid.long().cumsum(1)-1).masked_fill(~valid,a.size(1))
    ids=F.pad(a*0,(0,1)).scatter_(1,pos,a)[:,:-1]
    typ=(torch.arange(ids.shape[1],device='cuda')[None,:]>=product.ne(0).sum(1,keepdims=True)).long()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=model(input_ids=ids,attention_mask=ids.ne(0).long(),token_type_ids=typ).logits[:,0].float()
    return h
def train():
    p=Path(part)
    best=np.load(p/'top.npy',mmap_mode='r')
    qhard=np.array([a[a!=y[k]][:60] for k,a in enumerate(best[:20000])])
    d=F.normalize(torch.tensor(np.load(p/'doc.npy').astype('f'),device='cuda'),dim=-1)
    ids=T(y[pool]);dhard=[]
    for sl in chunk(pool,224):
        m=d[ids[sl]]@d.T
        m[torch.arange(sl.stop-sl.start),ids[sl]]=-3
        dhard.append(m.topk(30).indices.cpu().numpy())
    dhard=np.vstack(dhard)
    assert not (dhard==y[pool,None]).any()
    steps=3*math.ceil(len(pool)/28)
    opt=torch.optim.AdamW(model.parameters(),lr=1.9e-5,weight_decay=.02,fused=True)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/(.08*steps),max(.06,(steps-k)/(.92*steps))))
    for ep in range(3):
        order=np.random.permutation(len(pool));model.train();losses=[]
        for step,sl in enumerate(chunk(order,28)):
            ix=order[sl];i=pool[ix];n=len(i)
            a=qhard[i,np.random.randint(0,[7,4,3][ep],n)]
            b=qhard[i,np.random.randint([7,4,3][ep],[45,20,13][ep],n)]
            g=dhard[ix,np.random.randint([24,12,7][ep],size=n)]
            g=np.where((g==a)|(g==b),qhard[i,49],g)
            cols=np.argsort(np.random.random((n,5)),axis=1)[:,:(3 if step%4==1 else 5)]
            candidates=np.stack([y[i],a,b,g],axis=1)
            z=score(np.repeat(i,4),candidates.ravel(),np.repeat(cols,4,axis=0),True).view(n,4)
            loss=F.cross_entropy(z,torch.zeros(n,device='cuda',dtype=torch.long))
            loss+=.22*F.softplus(1+z[:,1:]-z[:,:1]).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();sched.step();losses.append(float(loss.detach()))
            if step%200==0:log('detail',part,ep+1,step,round(np.mean(losses),4))
        log('epoch trained',ep+1,round(np.mean(losses),4))
    torch.save(model.state_dict(),ck.with_suffix('.tmp'))
    ck.with_suffix('.tmp').replace(ck)
ck=out/(part+'_detail.pt')
if ck.exists():model.load_state_dict(torch.load(ck,map_location='cuda',weights_only=True))
else:train()
model.eval()
@torch.no_grad()
def infer(key):
    I,J,A,B,_=layout(key)
    c=np.load(Path(key)/'short.npy')[:,:64]
    slots=A[:,A[0]>=0]
    dest=out/(key+'_detail.npy')
    if dest.exists():return
    z=np.zeros(c.size,'f')
    for t,sl in enumerate(chunk(z,256)):
        i=np.arange(sl.start,sl.stop)//64
        z[sl]=score(I[i],c.ravel()[sl],slots[i]).cpu().numpy()
        if t%550==0:log('detail scoring',key,sl.stop,len(z))
    assert np.isfinite(z).all()
    writearr(dest,z.reshape(c.shape))
    log('details ready',key,c.shape)
for key in (['full'] if full else ['split','blind']):infer(key)
