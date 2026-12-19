"""Evaluate a bidirectional token alignment extension without selecting on either final holdout."""
from calibrate import *
from export import write
def expanded(part,sl):
    c,x=data(part,sl)
    v=np.load(Path(part)/'late_scores.npy',mmap_mode='r')[sl].copy()
    assert v.shape[:2]==c.shape and np.isfinite(v).all()
    raw=v*np.array([30,30,18],dtype='f')
    norm=(v-v.mean(1,keepdims=True))/v.std(1,keepdims=True).clip(.001)
    return c,np.concatenate([x,raw,norm],axis=2)
def post(c,score,cfg):
    return compete(c,score,cfg['method'],cfg['power'])
def evaluate():
    c,x=expanded('split',slice(0,4200))
    actual=y[dev]
    cfg=json.loads(Path('settings.json').read_text())
    sc=np.zeros(c.shape);sc0=sc.copy()
    for r in np.array_split(np.random.default_rng(222).permutation(len(dev)),3):
        ids=np.setdiff1d(np.arange(len(dev)),r)
        sc[r]=x[r]@calibrate(x[ids],c[ids],actual[ids])
        sc0[r]=x[r,:,:8]@calibrate(x[ids,:,:8],c[ids],actual[ids])
    before=post(c,sc0,cfg);after=post(c,sc,cfg)
    h0=hit(c,before,actual);h1=hit(c,after,actual)
    log('dev standalone late',stats(c,x[:,:,8]+x[:,:,9]+x[:,:,10],actual))
    log('dev with token alignment',h0,h1,'/ 4200')
    use=h1>h0+3
    weights=calibrate(x,c,actual)
    note={'weights':weights.tolist(),'before':h0,'after':h1,'use':bool(use),'method':cfg['method'],'power':cfg['power']}
    Path('extension.json').write_text(json.dumps(note,indent=2))
    log('frozen extension',use,weights.round(3).tolist())
    hold_stats={}
    for view,s in [('split',slice(4200,6000)),('blind',slice(None))]:
        c,x=expanded(view,s)
        assert len(c)==len(val)==1800
        z=post(c,x@weights,note)
        hold_stats[view]=hit(c,z,y[val])
        log('audit',view,hold_stats[view],stats(c,z,y[val]))
    Path('extension_validation.json').write_text(json.dumps(hold_stats,indent=2))
def predict_extra():
    ext=json.loads(Path('extension.json').read_text())
    c,x=expanded('full',slice(None))
    assert len(c)==19858
    score=x@np.array(ext['weights'])
    assert np.isfinite(score).all()
    p=post(c,score,ext)
    tab=json.loads(Path('outputs/hashes.json').read_text())
    for name,s in [('late',p),('late_bp',compete(c,score,'bp',.85)),('late_cap',compete(c,score,'cap',1.0))]:
        tab[name]=write(name,sort(c,s)[:,:10])
    Path('outputs/hashes.json').write_text(json.dumps(tab,indent=2))
    log('EXTRA_EXPORTED')
if __name__=='__main__':
    if sys.argv[1]=='dev':evaluate()
    else:predict_extra()
