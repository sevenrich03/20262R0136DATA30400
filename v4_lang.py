"""Date and review propensity from all description fields and catalog formatting, with leave-one-out predictions."""
from v4_history import *
from v4_score import init4,delta4,params,read4,learn,predict
from v4_mix import mix,merge,norm
def textmatrix():
    def lines():
        for d in cat:
            yield ' '.join((d[k] or '')[:2200] for k in ['title','features','description','store'])
    cv=TfidfVectorizer(sublinear_tf=True,ngram_range=(1,2),min_df=4,max_df=.035,dtype=np.float32)
    word=cv.fit_transform(lines())
    # Keep letter case and punctuation as a separate vocabulary.
    cv2=TfidfVectorizer(token_pattern=r"\w+|[^\w\s]+",lowercase=False,ngram_range=(1,1),min_df=3,max_df=.018,dtype=np.float32)
    exact=cv2.fit_transform(lines())
    meta=np.load(root/'style_vectors.npy').astype('f')
    f=np.log1p(np.maximum(0,meta))
    z=np.clip((f-f.mean(0))/f.std(0).clip(.006),-3,3)
    # Only the visible field layout enters this similarity.
    rows=sp.hstack([word*.84,exact*.59],format='csr')
    log('description vocabulary',rows.shape)
    return rows,T(z)
def estimate(part,X,z,R):
    pool=np.arange(20000) if part=='full' else ft
    support=y[pool]
    right=X[support].T.tocsr()
    word=X.tocsr()
    def kernel(ix):
        lex=T((word[ix]@right).toarray())
        a=z[ix]
        b=z[support]
        fmt=torch.exp(-.006*torch.cdist(a,b).square())
        return lex+.92*fmt+.22*fmt.square()+.35*lex*fmt+.003*(a@b.T)
    target=np.concatenate([R[pool].mean(1),R[pool,:,:6].std(1),
        R[pool,:,:2].min(1),R[pool,:,:2].max(1)],axis=1)
    center,scale=target.mean(0),target.std(0).clip(.025)
    v=T((target-center)/scale)
    n=len(pool)
    gram=torch.empty((n,n),dtype=torch.float32,device='cuda')
    for sl in chunk(pool,1400):gram[sl]=kernel(support[sl])
    gram.diagonal().add_(1.35)
    chol=torch.linalg.cholesky(gram)
    del gram
    coef=torch.cholesky_solve(v,chol)
    diag=torch.cholesky_inverse(chol).diagonal().clone()
    del chol
    fit=v-coef/diag[:,None]
    zz=np.empty((len(cat),v.size(-1)),'f')
    out=np.setdiff1d(np.arange(len(cat)),support)
    for sl in chunk(out,1280):zz[out[sl]]=(kernel(out[sl])@coef).cpu().numpy()
    zz[support]=fit.cpu().numpy()
    log('description predictability',part,np.round((fit*v).mean(0)[:6].cpu().numpy(),3).tolist())
    return zz,center,scale
def evidence(k,m,R):
    h,center,scale=m
    I,J,A,_,_=layout(k)
    c=np.load(Path(k)/'short.npy')[:,:64]
    a=A[:len(c),A[0]>=0]
    r=R[I[:len(c),None],a]
    q=np.concatenate([r.mean(1),r[:,:,:6].std(1),r[:,:,:2].min(1),r[:,:,:2].max(1)],axis=1)
    q=((q-center)/scale).clip(-3,3)[:,None,:];p=h[c].clip(-2.5,2.5)
    v=p*(q-.58*p)
    ix=[0,1,2,3,4,5,13,15,16,17,18,19,22]
    a=np.concatenate([v[:,:,ix],v[:,:,6:13].mean(2,keepdims=True),-np.abs(q[:,:,:2]-p[:,:,:2]),p[:,:,:6]],2)
    writearr(root/(k+'_lang.npy'),a.astype('f'))
def addlang(k):
    x=read4(k,'lang')
    return np.concatenate([x,norm(x)[:,:,[0,1,3,4,5,6,13,14,15,16]]],-1)
def assess_lang():
    cfg=json.loads((root/'locked.json').read_text())
    out={}
    for k in ['dev','hold','blind']:
        c,s,z,seen,band=init4(k)
        mat=read4(k,'lang')
        r=np.load(root/(k+'_all.npy'))
        baseline,prev=mix(c,s,r,cfg['params'])
        truth=y[dev] if k=='dev' else y[vt]
        if k=='dev':
            raw,w=learn(c,baseline,addlang(k),truth,lam=.029,bounds=(-.48,.55),basepen=.48)
            scores=[]
            for a in [0.,.5,.85,1.1]:
                res=merge(c,baseline+a*(raw-baseline),(*cfg['params'][-2:],1.))
                m=delta4(c,prev,res,truth)['model']
                scores.append([m[2]+.12*(m[1]+m[3])-160*m[4],a,m])
            alpha=max(scores)[1]
            out.update(scale=alpha,weights=w.tolist(),options=scores)
            log('dev incremental',[(i[1],i[2][2],i[2][4]) for i in scores])
            (root/'lang_lock.json').write_text(json.dumps(out,indent=2))
        else:raw=predict(w,baseline,addlang(k))
        fin=merge(c,baseline+alpha*(raw-baseline),(*cfg['params'][-2:],1.))
        out[k]=delta4(c,z,fin,truth)
        log(k,alpha,out[k])
    (root/'lang_compare.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=4):
        x,z=textmatrix();R=profiles()
        for part in sys.argv[1:]:
            model=estimate(part,x,z,R)
            for k in (['full'] if part=='full' else ['split','blind']):evidence(k,model,R)
            if part=='split':assess_lang()
            log('description ready',part)
