"""Exact phrase evidence for every reranking candidate, beyond retrieval depth."""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from dataset import CACHE, clean, load, seed
from phrases import tokens
from lexical import weighted

def main():
    seed()
    catalog,rows,_=load()
    v=CountVectorizer(analyzer=tokens,dtype=np.float32,min_df=2)
    d=v.fit_transform(clean(" ".join([x["title"]]*3+[x["store"],x["features"],x["description"]])) for x in catalog)
    q=sum(v.transform(clean(row['reviews'][i]['text']) for row in rows).sign() for i in range(5))
    idf=np.log((50001)/(1+np.bincount(d.indices,minlength=d.shape[1]))).astype('f')
    for k,m in [('d',d),('q',q),('dw',weighted(d,idf,.65)),('qw',weighted(q,idf,1.15))]:
        sparse.save_npz(CACHE/('fullphrase_'+k+'.npz'),m)
    np.save(CACHE/'fullphrase_idf.npy',idf)
if __name__=='__main__':main()
