"""Phrase matching with review consensus and title weighting."""
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

from dataset import clean, seed, load, CACHE
from lexical import retrieve, weighted


def tokens(text):
    words = [w for w in text.split() if w not in ENGLISH_STOP_WORDS and len(w) > 1]
    # Conservative plural normalization also makes phrase matches less brittle.
    words = [w[:-1] if len(w)>4 and w.endswith("s") and not w.endswith(("ss","us","is"))
             else w for w in words]
    yield from words
    for offset in (1, 2):
        for a, b in zip(words, words[offset:]):
            yield a + "_" + b


def main():
    seed()
    catalog, rows, _ = load()
    vec = CountVectorizer(analyzer=tokens, dtype=np.float32, min_df=2)
    docs = (clean(" ".join([x["title"]]*3 + [x["store"],x["features"],x["description"]]))
            for x in catalog)
    d = vec.fit_transform(docs)
    print("phrase vocab", d.shape, flush=True)
    q = sum(vec.transform(clean(row["reviews"][i]["text"]) for row in rows).sign()
            for i in range(5))
    df = np.bincount(d.indices, minlength=d.shape[1])
    idf = np.log((d.shape[0]+1)/(1+df)).astype("f")
    query = weighted(q, idf, 1.15)
    doc = weighted(d, idf, 0.65)
    retrieve(query, doc, "phrases")


if __name__ == "__main__":
    main()
