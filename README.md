# DATA304 · Recovering product links from five reviews

The system scores the full 50,000-item catalog with six retrieval channels. A weighted reciprocal-rank union retains 80 candidates. LightGBM LambdaRank uses 51 features to select ten distinct products per query. Training and inference run locally on CPU without model downloads or LLM calls.

## Reproduce from a clean clone

Use Linux x86-64, Python 3.12 and the original [course release](https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view?usp=sharing). Download project_release.zip without repacking it. Keep the release outside Git. Allow 12 GB RAM and 6 GB free disk space. Install libgomp1 on systems without the OpenMP runtime.

```bash
git clone https://github.com/sevenrich03/20262R0136DATA30400.git
cd 20262R0136DATA30400
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
bash run.sh ../project_release.zip
```

Alternatively place catalog.json, train_gold.json and test_queries.json directly under data/ and run bash run.sh. The script recomputes all intermediate matrices and models. Run from a clean directory or back up any previous outputs first. The ZIP route checks SHA-256 before extracting those three files.

## Results

Use **results/hybrid/2022320074_final.csv** for the selected system. Each method below has its own results directory and uses the same required basename. The numbers are local Recall@10 on a fixed 3,000-query validation split. No hidden labels are used.

| Directory | Scorer | Hits | R@10 |
|---|---|---:|---:|
| bm25 | Binary-query BM25 |657|0.2190|
| dense | 256-dimensional LSA |943|0.3143|
| finetuned | In-batch listwise query adaptation |1162|0.3873|
| title | Title and store cosine |1147|0.3823|
| word | All-field cosine |1322|0.4407|
| phrases | Five-review consensus with skip-bigrams |1537|0.5123|
| rrf | Six-channel fusion |1700|0.5667|
| scores_only | LambdaRank with 19 features |1733|0.5777|
| hybrid | LambdaRank with 51 features |1821|0.6070|

## Pipeline and verification

- dataset.py checks the release and fixes Python, NumPy and PyTorch seeds at 42. The first 3,000 indices of the NumPy default_rng(42) permutation are reserved. The remaining 17,000 labels train the query adapter. The same split generates test predictions.
- lexical.py, dense.py and phrases.py each save ranked candidates under cache/. The dense vocabulary and SVD use all supplied texts, including unlabeled test queries. No category labels, external training corpus or pretrained weights are required.
- rerank.py groups candidates by query. Only training groups containing a positive contribute to the ranking objective. Validation includes all queries, even candidate misses.
- audit.py verifies query order, header, catalog membership and uniqueness for all 19,858 rows in each CSV. See results/audit.json for hashes, metrics and paired changes. Rerun with python audit.py. Floating-point differences across CPUs can change close ties.

Do not commit the release, raw text, generated caches or prediction files.
