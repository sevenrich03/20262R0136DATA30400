"""Aggregate, paired diagnostics on the 1,800 held-out queries. Does not tune parameters."""
from blend import *
from scipy.stats import binomtest
import math
def paired(a,b):
    # Paired bootstrap under independent query sampling, without storing any review text.
    win=int((~a&b).sum()); loss=int((a&~b).sum())
    n=len(a)
    rep=np.random.default_rng(42).multinomial(n,[win/n,loss/n,1-(win+loss)/n],50000)
    low,high=np.quantile((rep[:,0]-rep[:,1])/n,[.025,.975])
    return dict(gain=win,loss=loss,net=win-loss,delta=(win-loss)/n,
                interval95=[float(low),float(high)],
                mcnemar_exact_p=float(binomtest(win,win+loss).pvalue) if win+loss else 1.)
def readout(part):
    mixed=part=='split'
    sl=slice(4200,6000) if mixed else slice(None)
    c,x=expanded(part,sl)
    actual=y[val]
    assert len(actual)==len(c)==1800
    def success(z,k=10):return (z[:,:k]==actual[:,None]).any(axis=1)
    start=json.loads(Path('settings.json').read_text())
    ext=json.loads(Path('extension.json').read_text())
    init=x[:,:,:8]@np.asarray(start['weights'])
    adjust=post(c,init,start)
    end=post(c,x@np.asarray(ext['weights']),ext)
    h0=success(sort(c,init));h1=success(sort(c,adjust));h2=success(sort(c,end))
    assert h1.sum()==json.loads((Path(part)/'heldout.json').read_text())['calibrated'][0]
    assert h2.sum()==json.loads(Path('extension_validation.json').read_text())[part]
    stage=np.load(Path(part)/'candidates.npy')[sl]
    cov160=success(stage,160);cov64=success(c,64)
    assert not (cov64&~cov160).any() and not (h2&~cov64).any()
    bm=success(getlex(part,'bm')[sl])
    word=success(getlex(part,'word')[sl])
    hits={'bm25':int(bm.sum()),'lexical':int(word.sum()),'fused':int(success(stage).sum()),
          'ltr':int(success(c).sum()),'ce_blend':int(h0.sum()),'adjusted':int(h1.sum()),'late':int(h2.sum())}
    if not mixed:hits['dense_five']=int(success(np.load('split/top.npy')[val]).sum())
    stats={'n':len(c),'hits10':hits,'candidate_coverage':[int(cov160.sum()),int(cov64.sum())],
           'missed_at_160':int((~cov160).sum()),'removed_by_64':int((cov160&~cov64).sum()),
           'ranked_11_to_64':int((cov64&~h2).sum()),'competition':paired(h0,h1),
           'token_extension':paired(h1,h2),'ltr_to_extended':paired(success(c),h2)}
    if mixed:
        stats.update(reference_hits=int(h2[1::2].sum()),no_reference_hits=int(h2[::2].sum()))
    return stats
if __name__=='__main__':
    values={k:readout(k) for k in ['split','blind']}
    Path('validation_audit.json').write_text(json.dumps(values,indent=2))
    for part,v in values.items():
        log('AUDIT',part,v['hits10'],v['token_extension'])
