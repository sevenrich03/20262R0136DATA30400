"""Train a shared Transformer on review sets and product fields, using only supplied pairs."""
from common import *
import torch
from torch.nn import functional as F
from transformers import AutoModel,AutoTokenizer
seed_cuda()
assert torch.cuda.is_available()
cat,tr,te,y=load()
fit,lr,hold=split()
Q=tr+te
part=sys.argv[1] if len(sys.argv)>1 else 'split'
full=part=='full'
run=Path(part);run.mkdir(exist_ok=True)
model_id='intfloat/e5-base-unsupervised'
rev='6003a5b7ce770b0549203e41115b9fc683f16dad'
tok=AutoTokenizer.from_pretrained(model_id,revision=rev,trust_remote_code=False)
enc=AutoModel.from_pretrained(model_id,revision=rev,trust_remote_code=False,use_safetensors=True).cuda()
log('Encoder ready',part, torch.cuda.get_device_name(),len(fit))
def tokenize(lines):
    out=[]
    for a in range(0,len(lines),1000):
        out.extend(tok(lines[a:a+1000],add_special_tokens=False,truncation=True,max_length=480)['input_ids'])
    return out
def save_tokens():
    import pickle
    cache=Path('tok_e5.pkl')
    if cache.exists():
        with cache.open('rb') as f: return pickle.load(f)
    doc=tokenize([clean(x['title'])+' [SEP] '+clean(x['store'])+' [SEP] '+clean(x['features'])+' [SEP] '+clean(x['description']) for x in cat])
    log('catalog tokenized')
    rr=tokenize([clean(r['text']) for q in Q for r in q['reviews']])
    with cache.with_suffix('.tmp').open('wb') as f: pickle.dump((doc,rr),f,protocol=5)
    cache.with_suffix('.tmp').replace(cache)
    return doc,rr
docs,revs=save_tokens()
log('reviews tokenized',len(revs))
cls,sep=tok.cls_token_id,tok.sep_token_id
qp=[cls]+tok.encode('query: ',add_special_tokens=False)
dp=[cls]+tok.encode('passage: ',add_special_tokens=False)
rp=rvperm()
def packed(i,limit=288,aug=False,view='all'):
    ids=list(range(5))
    if aug:
        random.shuffle(ids)
        if random.random()<.25: ids=ids[:random.choice([3,4])]
    if view=='three': ids=rp[i,:3]
    if view=='two': ids=rp[i,3:]
    if isinstance(view,int):ids=[view]
    rows=[revs[5*i+j] for j in ids]
    rem=limit-len(qp)-len(rows)
    sizes=[0]*len(ids)
    for count,j in enumerate(sorted(range(len(rows)),key=lambda j:len(rows[j]))):
        k=min(len(rows[j]),rem//(len(rows)-count))
        sizes[j]=k; rem-=k
    seq=qp.copy()
    for row,b in zip(rows,sizes):
        s=random.randint(0,len(row)-b) if aug and random.random()<.40 else 0
        seq.extend(row[s:s+b]);seq.append(sep)
    return seq
def docids(i,limit=160):
    return dp+docs[i][:limit-len(dp)-1]+[sep]
def pad(rows):
    a=np.zeros((len(rows),8*((max(map(len,rows))+7)//8)),np.int64)
    for j,r in enumerate(rows):a[j,:len(r)]=r
    x=torch.from_numpy(a).cuda(non_blocking=True)
    return x,(x!=0).long()
def vec(rows):
    x,m=pad(rows)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=enc(input_ids=x,attention_mask=m).last_hidden_state
        z=(z*m.unsqueeze(-1).to(z.dtype)).sum(1,dtype=torch.float32)/m.sum(1,keepdim=True).clamp_min(1)
    return F.normalize(z,dim=1)
@torch.no_grad()
def embed(ids,fn,b=192):
    enc.eval();out=[]
    for i in range(0,len(ids),b):
        out.append(vec([fn(int(j)) for j in ids[i:i+b]]).half().cpu())
        if i and i%(b*100)==0:log('encoded',i,'/',len(ids))
    return torch.cat(out).numpy()
def candidates(q,d,k=200):
    D=torch.from_numpy(d).cuda()
    out=[]
    for i in range(0,len(q),400):
        z=torch.from_numpy(q[i:i+400]).cuda().float()@D.float().T
        out.append(z.topk(k,dim=1).indices.int().cpu().numpy())
    return np.vstack(out)
def run_epochs():
    pool=np.arange(len(tr)) if full else fit
    b=96
    steps=math.ceil(len(pool)/b)
    epochs=4
    opt=torch.optim.AdamW(enc.parameters(),lr=2.2e-5,weight_decay=.01,fused=True)
    total=steps*epochs
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min((1+s)/(total*.08),max(.08,(total-s)/(total*.92))))
    for ep in range(epochs):
        enc.train()
        order=np.random.permutation(pool)
        losses=[]
        for t,start in enumerate(range(0,len(order),b)):
            idx=order[start:start+b]
            q=vec([packed(int(i),256,True) for i in idx])
            d=vec([docids(y[i],144) for i in idx])
            logits=(q@d.T)*36
            lab=torch.arange(len(idx),device='cuda')
            loss=0.7*F.cross_entropy(logits,lab)+0.3*F.cross_entropy(logits.T,lab)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(),1.0)
            opt.step();sched.step()
            losses.append(float(loss.detach()))
            if t in (0,20,50,100,145,190):log('epoch',ep+1,'step',t+1,steps,'loss',round(np.mean(losses),4),'GB',round(torch.cuda.max_memory_allocated()/1e9,2))
        log('epoch end',ep+1,'loss',round(np.mean(losses),5))
        if ep in [1,3]:
            torch.save(enc.state_dict(),run/'encoder.tmp')
            (run/'encoder.tmp').replace(run/'encoder.pt')
if not (run/'trained.ok').exists():
    run_epochs()
    (run/'trained.ok').write_text('4')
else: enc.load_state_dict(torch.load(run/'encoder.pt',weights_only=True,map_location='cuda'))
def make(key,ids,fn,b=192):
    f=run/(key+'.npy')
    if not f.exists():
        arr=embed(ids,fn,b)
        assert np.isfinite(arr).all()
        writearr(f,arr)
    a=np.load(f,mmap_mode='r')
    log('vectors ready',key,a.shape)
    return a
d=make('doc',range(len(cat)),lambda j:docids(j,192))
q=make('group',range(len(Q)),lambda i:packed(i,352),128)
if not full:log("dense development",recall(candidates(q[lr],d),y[lr]))
writearr(run/'top.npy',candidates(q,d,256))
log('DENSE_READY')
if not full:
    q3=make('q3',np.r_[lr,hold],lambda i:packed(i,256,False,'three'),160)
    log('three development',recall(candidates(q3[:len(lr)],d),y[lr]))
r=make('single',range(len(Q)*5),lambda j:packed(j//5,112,False,j%5),320)
log("DENSE_DONE")
