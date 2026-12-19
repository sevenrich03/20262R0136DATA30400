"""Final 19,858-query pass. Keep the baseline immutable and replay the new output on CPU."""
from v2_correct import *
from check_data import verify_csv
import csv,shutil
def main():
    cfg=json.loads((V/'correction.json').read_text())
    c,x=ingredients('full',slice(None))
    assert x.shape==(19858,64,27) and c.shape==(19858,64)
    assert np.isfinite(x).all() and all(len(set(v))==64 for v in c)
    raw,adjusted,z,shift=finalize_scores(c,x,cfg)
    assert np.isfinite(z).all()
    orig=post(c,x[:,:,:14]@np.asarray(cfg0['weights']),cfg0)
    before=sort(c,orig)[:,:10]
    chosen=sort(c,z)[:,:10]
    with open('2022320074_final.csv',encoding='utf-8',newline='') as f:
        rows=list(csv.reader(f))[1:]
        assert all(row[1:]==[cat[k]['item_id'] for k in order] for row,order in zip(rows,before))
    ref=x[:,:,23].astype(bool)
    coverage=lambda s:float((softmax(s,axis=1)*ref).sum(1).mean())
    log('full reference probability',coverage(raw),coverage(adjusted),coverage(z))
    overlap=(before[:,:,None]==chosen[:,None,:]).any(2).sum(1)
    h=write('revision2',chosen)
    dst=V/'2022320074_final.csv'
    shutil.copyfile('outputs/revision2/2022320074_final.csv',dst)
    assert verify_csv(dst,cat,te)==h
    np.savez_compressed(V/'cpu.npz',candidate=c.astype('uint16'),logits=adjusted)
    with np.load(V/'cpu.npz',allow_pickle=False) as ar:
        idx=ar['candidate'].astype('i')
        vals=ar['logits']
    recal=reweight(idx,vals,*cfg['post'])
    assert np.array_equal(recal,z)
    replay=idx[np.arange(len(idx))[:,None],np.argsort(-recal,axis=1,kind='stable')[:,:10]]
    replayfile=V/'cpu_replay.csv'
    with replayfile.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['query_id']+['item_id_'+str(i) for i in range(1,11)])
        w.writerows([q['query_id']]+[cat[k]['item_id'] for k in rr] for q,rr in zip(te,replay))
    assert dst.read_bytes()==replayfile.read_bytes()
    writearr(V/'top10.npy',chosen.astype('i'))
    stats={'sha256':h,'bytes':dst.stat().st_size,'training':len(tr),'queries':len(te),'catalog':len(cat),'count':10,
           'mean_retained':float(overlap.mean()),'unchanged_sets':int((overlap==10).sum()),
           'same_first':float((before[:,0]==chosen[:,0]).mean()),'seen_top10':float(np.isin(chosen,y).mean()),
           'ref_mass_raw':coverage(raw),'ref_mass_adjusted':coverage(adjusted),'ref_mass_final':coverage(z),
           'shift':float(shift),'distinct_first':int(len(set(chosen[:,0]))),'cpu_match':True}
    (V/'receipt.json').write_text(json.dumps(stats,indent=2))
    log('prior in top10',round(float(np.mean(overlap)),4),'shift',shift,'unique first',stats['distinct_first'])
    log('VERIFIED_V2',h)
if __name__=='__main__':main()
