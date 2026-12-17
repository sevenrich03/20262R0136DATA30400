"""Train the pair classifier and apply the selected ensemble parameters."""

import gc

import lightgbm as lgb
import numpy as np

from dataset import CACHE, load, seed, split, export
from probability import adjust as adjust_probability
from transductive import adjust as adjust_rank
from combine_final import blend


def fit_probability():
    seed()
    cat, rows, y = load()
    tr, va = split(y)
    c = np.load(CACHE / "sem_c.npy")
    raw = np.load(CACHE / "sem_raw.npy", mmap_mode="r")
    inv = np.load(CACHE / "sem_inverse.npy", mmap_mode="r")
    categories = np.load(CACHE / "sem_categories.npy", mmap_mode="r")
    # Complement the calibrated raw features with local semantic cosine scores.
    z = np.load(CACHE / "pretrained_vectors.npz")
    q, d = z["q"], z["d"]
    qt = np.load(CACHE / "semantic_tuned_q.npy")

    def feat(ids):
        sv = []
        for j in range(0, len(ids), 32):
            ii = ids[j : j + 32]
            dv = d[c[ii]]
            sv.append(
                np.stack(
                    [
                        np.einsum("bkd,bd->bk", dv, q[ii]),
                        np.einsum("bkd,bd->bk", dv, qt[ii]),
                    ],
                    2,
                )
            )
        s = np.concatenate(sv)
        return np.concatenate([raw[ids], inv[ids], categories[ids], s], 2)

    x = feat(tr)
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.055,
        num_leaves=31,
        max_depth=7,
        min_child_samples=100,
        max_bin=63,
        reg_lambda=3.0,
        n_jobs=5,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
        random_state=42,
    )
    print("prob fit", x.shape, flush=True)
    model.fit(
        x.reshape(-1, x.shape[-1]), (c[tr] == y[tr, None]).ravel().astype(np.int8)
    )
    model.booster_.save_model(str(CACHE / "probability_model.txt"))
    del x
    gc.collect()
    score = np.empty(c.shape, "f")
    for a in range(0, len(c), 1024):
        b = min(a + 1024, len(c))
        f = feat(np.arange(a, b))
        score[a:b] = model.predict(f.reshape(-1, f.shape[-1]), raw_score=True).reshape(
            b - a, -1
        )
    np.save(CACHE / "probability_scores.npy", score)
    out = np.take_along_axis(c, np.argsort(-score, axis=1), axis=1)
    export("probability", out, cat, rows, y)
    return cat, rows, y, tr, va, c, score


def main():
    catalog, rows, labels, train, valid, candidates, scores = fit_probability()
    rank_order = np.load(CACHE / "semantic_final_order.npy")

    # Parameters selected in the recorded development experiments.
    probability_order = adjust_probability(
        candidates,
        scores,
        labels,
        train,
        valid,
        alpha=0.35,
        cap=1.0,
        known=0.01,
        iterations=35,
        rank_order=rank_order,
    )
    export(
        "probability_competition",
        probability_order,
        catalog,
        rows,
        labels,
        {"blend": True, "alpha": 0.35, "capacity": 1.0, "known_capacity": 0.01},
    )
    np.save(CACHE / "probability_competition_order.npy", probability_order)

    calibrated_rank = adjust_rank(
        rank_order,
        labels,
        train,
        valid,
        alpha=0.8,
        cap=1.0,
        known_cap=0.01,
        iterations=30,
    )
    export(
        "semantic_competition",
        calibrated_rank,
        catalog,
        rows,
        labels,
        {"alpha": 0.8, "cap": 1.0, "known": 0.01},
    )
    np.save(CACHE / "semantic_competition_order.npy", calibrated_rank)

    # Match the selected ensemble; training rows are irrelevant to export.
    probability_order[train] = candidates[train]
    calibrated_rank[train] = candidates[train]
    final = blend(calibrated_rank, probability_order, candidates, weight=0.25)
    export(
        "calibrated_ensemble",
        final,
        catalog,
        rows,
        labels,
        {"weight_probability": 0.25},
    )
    np.save(CACHE / "calibrated_ensemble_order.npy", final)


if __name__ == "__main__":
    main()
