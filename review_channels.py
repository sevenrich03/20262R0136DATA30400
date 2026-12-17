"""Catalog-only title, consensus phrase, and character retrieval."""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer,ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from dataset import CACHE,clean,load,seed,export
from lexical import retrieve,weighted
from phrases import tokens

def stemwords(s):
    for w in s.split():
        if w not in ENGLISH_STOP_WORDS and len(w)>1:
            if len(w)>4 and w.endswith('ies'):w=w[:-3]+'y'
            elif len(w)>4 and w.endswith('s') and not w.endswith(('ss','us','is')):w=w[:-1]
            yield w

def main():
    seed()
    catalog,rows,y=load()
    titles=[clean(x['title']+' '+x['store']) for x in catalog]
    reviews=[clean(r['text']) for row in rows for r in row['reviews']]
    for name, analyzer, minimum in [('consensus',stemwords,1),('titlephrase',tokens,1)]:
        v=CountVectorizer(analyzer=analyzer,min_df=minimum,dtype=np.float32)
        d=v.fit_transform(titles)
        q5=v.transform(reviews)
        q=sum(q5[i::5].sign() for i in range(5)).tocsr()
        qsum=sum(q5[i::5] for i in range(5)).tocsr()
        idf=np.log1p((len(catalog)+.5)/(np.bincount(d.indices,minlength=d.shape[1])+.5)).astype('f')
        doc=weighted(d,idf,.75)
        query=weighted(q,idf,1.2)
        pred=retrieve(query,doc,name)
        export(name,pred,catalog,rows,y)
        for key,m in [('d',d),('q',q),('qsum',qsum),('q5',q5),('dw',doc),('qw',query)]:
            sparse.save_npz(CACHE/(name+'_'+key+'.npz'),m)
        np.save(CACHE/(name+'_idf.npy'),idf)
    del q5,qsum,q,doc,query,d
    # Use character n-grams on title terms; unique words limit long-review repetition.
    v=CountVectorizer(analyzer='char_wb',ngram_range=(3,4),min_df=3,max_features=100000,dtype=np.float32)
    d=v.fit_transform(titles)
    q=v.transform(' '.join(sorted(set(' '.join(reviews[i:i+5]).split())-ENGLISH_STOP_WORDS)) for i in range(0,len(reviews),5))
    idf=np.log1p((len(catalog)+.5)/(np.bincount(d.indices,minlength=d.shape[1])+.5)).astype('f')
    dw=weighted(d,idf,.9)
    qw=weighted(q,idf,1.15)
    pred=retrieve(qw,dw,'chars')
    export('chars',pred,catalog,rows,y)
    sparse.save_npz(CACHE/'chars_dw.npz',dw)
    sparse.save_npz(CACHE/'chars_qw.npz',qw)
if __name__=='__main__':main()
