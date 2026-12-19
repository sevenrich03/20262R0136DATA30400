"""Offline tests. No browser, private labels, or GPU calls are needed."""
import unittest, tempfile, hashlib, json
from pathlib import Path
import numpy as np
from check_data import verify_splits, verify_csv
from replay import adjust, replay
from calibrate import compete, sort, cat,te
class Protocol(unittest.TestCase):
    def test_splits(self):
        verify_splits()
    def test_replay_matches_calibration(self):
        rng=np.random.default_rng(42)
        c=np.array([rng.choice(500,64,replace=False) for _ in range(600)])
        s=rng.normal(size=c.shape)
        for m in ('none','bp','ds','cap'):
            self.assertTrue(np.array_equal(compete(c,s,m,.55),adjust(c,s,m,.55)))
        for m in ('bp','ds','cap'):
            # Changing the test block must not alter a separately normalized validation block.
            v=compete(c[:300],s[:300],m,.55)
            s[300:]+=rng.normal(size=s[300:].shape)*2
            self.assertTrue(np.array_equal(v,compete(c[:300],s[:300],m,.55)))
    def test_replay_full_dimensions(self):
        rng=np.random.default_rng(123)
        c=(np.arange(19858)[:,None]+np.arange(64)[None,:])%50000
        s=rng.normal(size=c.shape)
        a=sort(c,compete(c,s,'ds',.55))[:,:10]
        query=np.asarray([r['query_id'] for r in te])
        items=np.asarray([r['item_id'] for r in cat])
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t)
            p=folder/'trial.csv'
            data='query_id,'+','.join('item_id_'+str(j) for j in range(1,11))+'\n'
            data+=''.join(str(q)+','+','.join(items[idx])+'\n' for q,idx in zip(query,a))
            h=hashlib.sha256(data.encode()).hexdigest()
            f=folder/'trial.npz'
            np.savez(f,candidate=c.astype(np.uint16),logit=s,catalog=items,query=query,info=json.dumps(dict(method='ds',power=.55,sha256=h)))
            self.assertEqual(replay(f,p),h)
            self.assertEqual(verify_csv(p,cat,te),h)
            p.write_text(data.replace('item_id_1,','bad,'),encoding='utf-8')
            with self.assertRaises(AssertionError):verify_csv(p,cat,te)
if __name__=='__main__':unittest.main(verbosity=2)
