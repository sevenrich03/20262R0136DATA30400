"""Export the locked ensemble, verify from stored scores, and keep the third revision."""
from v4_refit import *
from check_data import verify_csv
import csv,shutil
def finalize():
    c,raw,z,ref,r,band,cfg=pipeline()
    assert c.shape==r.shape==(19858,64)
    assert np.array_equal(r,np.isin(c,y))
    assert all(len(np.unique(row))==64 for row in c)
    before=sort(c,ref)[:,:10]
    assert np.array_equal(before,np.load(U/'top10.npy'))
    assert np.isfinite(raw).all() and np.isfinite(z).all()
    chosen=sort(c,z)[:,:10]
    overlap=(before[:,:,None]==chosen[:,None,:]).any(2).sum(1)
    coverage=lambda sc:float((softmax(sc,axis=1)*r).sum(1).mean())
    for name,logits in [('V3',ref),('V4',z)]:
        q=(softmax(logits,1)*r).sum(1)
        log(name,'mass by category prevalence',np.round([q[band==i].mean() for i in range(3)],4).tolist())
    h=write('revision4',chosen)
    dst=D4/'2022320074_final.csv'
    shutil.copyfile('outputs/revision4/2022320074_final.csv',dst)
    assert verify_csv(dst,cat,te)==h
    np.savez_compressed(D4/'cpu.npz',candidates=c.astype('uint16'),logits=raw)
    with np.load(D4/'cpu.npz',allow_pickle=False) as fp:
        idx=fp['candidates'].astype('i')
        vals=fp['logits']
    a,p=cfg['params'][-2:]
    replay=merge(idx,vals,(a,p,1.))
    assert np.array_equal(z,replay)
    order=np.take_along_axis(idx,(-replay).argsort(axis=1,kind='stable')[:,:10],axis=1)
    f=D4/'cpu_replay.csv'
    with f.open('w',encoding='utf-8',newline='') as file:
        writer=csv.writer(file,lineterminator='\n')
        writer.writerow(['query_id']+['item_id_'+str(i) for i in range(1,11)])
        writer.writerows([q['query_id']]+[cat[k]['item_id'] for k in rr] for q,rr in zip(te,order))
    assert dst.read_bytes()==f.read_bytes()
    writearr(D4/'top10.npy',chosen.astype('i'))
    stats=dict(sha256=h,bytes=dst.stat().st_size,training=len(tr),queries=len(te),catalog=len(cat),count=10,
        prev_sha256=hashlib.sha256((U/'2022320074_final.csv').read_bytes()).hexdigest(),
        mean_retained=float(overlap.mean()),unchanged_sets=int((overlap==10).sum()),
        same_first=float((before[:,0]==chosen[:,0]).mean()),seen_top10=float(np.isin(chosen,y).mean()),
        ref_mass_v3=coverage(ref),ref_mass_final=coverage(z),
        distinct_first=int(len(set(chosen[:,0]))),cpu_match=True,params=cfg['params'])
    assert stats['prev_sha256']==json.loads((U/'receipt.json').read_text())['sha256']
    (D4/'receipt.json').write_text(json.dumps(stats,indent=2))
    log('sets untouched',stats['unchanged_sets'],'avg retained',round(stats['mean_retained'],4),'avg ref@10',round(stats['seen_top10'],4),'ref probability',round(stats['ref_mass_final'],4))
    log('VERIFIED_V4',h)
if __name__=='__main__':finalize()
