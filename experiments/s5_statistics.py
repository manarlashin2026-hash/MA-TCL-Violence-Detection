"""Stage 5. Tables and tests. The comparisons and the primary outcome were fixed in 01_protocol/PROTOCOL.md before the runs."""
from common import *
import csv
from scipy import stats
from sklearn.metrics import f1_score, average_precision_score, roc_curve

PRIMARY = ("S-contact", "S-none")
SECONDARY = [("S-contact", "S-motion"), ("S-contact", "P-none"), ("P-contact", "P-none"), ("P-contact", "P-motion"), ("P-orig", "P-none"), ("P-orig", "P-motion"), ("S-none", "P-none")]

def metrics(y, p):
    h = p > .5; tp, fp, fn, tn = (h & (y == 1)).sum(), (h & (y == 0)).sum(), (~h & (y == 1)).sum(), (~h & (y == 0)).sum(); fpr, tpr, _ = roc_curve(y, p)
    return dict(accuracy=(tp + tn) / len(y), macro_f1=f1_score(y, h, average="macro"), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1), FP=int(fp), FN=int(fn),
                roc_auc=auc(p, y), avg_precision=average_precision_score(y, p), fpr_at_recall85=float(fpr[np.argmax(tpr >= .85)]))

def wcsv(name, rows):
    if rows:
        with open(os.path.join(RES, name), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def fmt(v, k):
    return f"{np.mean(v):.1f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.1f}" if k in ("FP", "FN") else f"{100*np.mean(v):.2f} ± {100*np.std(v, ddof=1) if len(v) > 1 else 0:.2f}"

def main():
    z = np.load(D("features", "clips.npz")); d = np.load(D("features", "descriptors.npz")); y, grp = z["label"], d["group"]; md = ["# Results (written automatically by s5_statistics.py)", ""]
    R = {}
    for f in glob.glob(os.path.join(RUNS, "*", "metrics.json")):
        m = jload(f); m["P"] = dict(np.load(os.path.join(os.path.dirname(f), "predictions.npz"))); R[m["name"]] = m
    rwf = {a: sorted([m for m in R.values() if m["dataset"] == "rwf" and m["arm"] == a], key=lambda m: m["seed"]) for a in ARMS}
    per, tab = [], []
    KEYS = ["accuracy", "macro_f1", "precision", "recall", "specificity", "FP", "FN", "roc_auc", "avg_precision", "fpr_at_recall85"]
    te = d["test"]; yt = y[te]; clean = ~np.isin(te, d["near_test"]); M = {}
    for a, ms in rwf.items():
        if not ms:
            continue
        M[a] = {m["seed"]: metrics(yt, m["P"]["test_prob"]) for m in ms}
        for m in ms:
            q = M[a][m["seed"]]; scp = m["P"]["sc_prob"]; ys = y[m["P"]["sc_idx"]]; ov = ~np.isin(m["P"]["sc_idx"], d["sc_overlap"])
            per.append(dict(arm=a, seed=m["seed"], best_epoch=m["best_epoch"], val_f1=m["val_f1"], **q, acc_last_epoch=float(((m["P"]["test_prob_last_epoch"] > .5) == yt).mean()), acc_without_near_duplicates=float(((m["P"]["test_prob"] > .5) == yt)[clean].mean()),
                            sc_zero_shot_accuracy=float(((scp > .5) == ys)[ov].mean()), sc_zero_shot_auc=auc(scp[ov], ys[ov]), minutes=m["seconds"] / 60, peak_vram_gb=m["peak_vram_gb"]))
        rows = [p for p in per if p["arm"] == a]
        tab.append(dict(arm=a, runs=len(rows), **{k: fmt([r[k] for r in rows], k) for k in KEYS + ["acc_last_epoch", "acc_without_near_duplicates", "sc_zero_shot_accuracy", "sc_zero_shot_auc"]}))
    wcsv("05_rwf_every_run.csv", per); wcsv("05_rwf_summary.csv", tab)
    md += ["## RWF-2000 official test set (400 clips), mean ± SD over seeds, %", "", "| Model | runs | Acc. | Macro-F1 | Recall | Specificity | FP | FN | ROC-AUC |", "|---|---|---|---|---|---|---|---|---|"] + [f"| {t['arm']} | {t['runs']} | {t['accuracy']} | {t['macro_f1']} | {t['recall']} | {t['specificity']} | {t['FP']} | {t['FN']} | {t['roc_auc']} |" for t in tab] + [""]
    # ---------- paired comparisons ----------
    rng = np.random.default_rng(0); B = 5000 if not SMOKE else 200; ug, gi = np.unique(grp[te], return_inverse=True); W = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[gi] for _ in range(B)]).astype(np.float32)
    def boot(H, S):                                 # H: (seeds, clips) bool; S: (B, seeds) resampled seed positions
        pos, neg = (yt == 1).astype(np.float32), (yt == 0).astype(np.float32); H = H.astype(np.float32)
        tp, fp = W @ (H * pos).T, W @ (H * neg).T; p, n = (W @ pos)[:, None], (W @ neg)[:, None]; fn, tn = p - tp, n - fp; f = lambda a, b, c: 2 * a / np.maximum(2 * a + b + c, 1)
        g = lambda X: np.take_along_axis(X, S, 1).mean(1); return dict(accuracy=g((tp + tn) / (p + n)), macro_f1=g(.5 * (f(tp, fp, fn) + f(tn, fn, fp))), specificity=g(tn / np.maximum(n, 1)), recall=g(tp / np.maximum(p, 1)))
    comp = []
    for i, (a, b) in enumerate([PRIMARY] + SECONDARY):
        if a not in M or b not in M:
            continue
        s = sorted(set(M[a]) & set(M[b]))
        if len(s) < 2:
            continue
        pa, pb = (np.stack([[m for m in rwf[q] if m["seed"] == k][0]["P"]["test_prob"] for k in s]) for q in (a, b)); S = rng.integers(0, len(s), (B, len(s))); ba, bb = boot(pa > .5, S), boot(pb > .5, S)
        ea, eb = (pa.mean(0) > .5) == yt, (pb.mean(0) > .5) == yt; n10, n01 = int((ea & ~eb).sum()), int((~ea & eb).sum()); row = dict(comparison=f"{a} minus {b}", role="primary" if i == 0 else "secondary", seeds=len(s))
        for k in ("macro_f1", "accuracy", "specificity", "recall"):
            df = np.array([M[a][q][k] - M[b][q][k] for q in s]); ci = np.quantile(ba[k] - bb[k], [.025, .975])
            row.update({f"{k}_diff": 100 * df.mean(), f"{k}_ci_low": 100 * ci[0], f"{k}_ci_high": 100 * ci[1], f"{k}_t_p": float(stats.ttest_1samp(df, 0).pvalue) if df.std() > 0 else 1.0, f"{k}_wilcoxon_p": float(stats.wilcoxon(df).pvalue) if (df != 0).any() else 1.0})
        for k in ("roc_auc", "fpr_at_recall85"):
            df = np.array([M[a][q][k] - M[b][q][k] for q in s]); row.update({f"{k}_diff": 100 * df.mean(), f"{k}_t_p": float(stats.ttest_1samp(df, 0).pvalue) if df.std() > 0 else 1.0})
        row.update(ensemble_corrected=n10, ensemble_broken=n01, mcnemar_exact_p=float(stats.binomtest(n10, n10 + n01).pvalue) if n10 + n01 else 1.0); comp.append(row)
    sec = [r for r in comp if r["role"] == "secondary"]; o = np.argsort([r["macro_f1_t_p"] for r in sec]); run = 0
    for r in comp:
        r["macro_f1_holm_p"] = r["macro_f1_t_p"]
    for j, i in enumerate(o):
        run = max(run, min(1, (len(sec) - j) * sec[i]["macro_f1_t_p"])); sec[i]["macro_f1_holm_p"] = run
    wcsv("05_rwf_comparisons.csv", comp)
    md += ["## Paired differences (percentage points)", "", "CI: 95%, resampling seeds and test source videos together. Holm correction over the secondary comparisons.", "", "| Comparison | Role | ΔMacro-F1 [95% CI] | p (Holm) | ΔSpecificity [95% CI] | ΔRecall [95% CI] | McNemar p (ensemble) |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r['comparison']} | {r['role']} | {r['macro_f1_diff']:+.2f} [{r['macro_f1_ci_low']:+.2f}, {r['macro_f1_ci_high']:+.2f}] | {r['macro_f1_holm_p']:.3f} | {r['specificity_diff']:+.2f} [{r['specificity_ci_low']:+.2f}, {r['specificity_ci_high']:+.2f}] | {r['recall_diff']:+.2f} [{r['recall_ci_low']:+.2f}, {r['recall_ci_high']:+.2f}] | {r['mcnemar_exact_p']:.3f} |" for r in comp] + [""]
    # ---------- SC-Fight-300 cross-validation: every clip is tested ----------
    sc = []
    for a in SC_ARMS:
        for r in range(SC_REPEATS):
            fs = [m for m in R.values() if m["dataset"] == "sc" and m["arm"] == a and m["repeat"] == r]
            if len(fs) == SC_FOLDS:
                q = metrics(np.concatenate([y[m["P"]["test_idx"]] for m in fs]), np.concatenate([m["P"]["test_prob"] for m in fs])); sc.append(dict(arm=a, repeat=r, clips=sum(len(m["P"]["test_idx"]) for m in fs), **q))
    wcsv("05_scfight_cross_validation.csv", sc)
    if sc:
        md += ["## SC-Fight-300, 5-fold cross-validation (all 300 clips tested), mean over repeats, %", "", "| Model | Acc. | Macro-F1 | Recall | Specificity | ROC-AUC |", "|---|---|---|---|---|---|"]
        for a in SC_ARMS:
            v = [r for r in sc if r["arm"] == a]
            if v:
                md.append(f"| {a} | " + " | ".join(f"{100*np.mean([r[k] for r in v]):.2f}" for k in ("accuracy", "macro_f1", "recall", "specificity", "roc_auc")) + " |")
        md.append("")
    # ---------- does attention follow contact? ----------
    att = []
    for a in ("S-motion", "S-contact"):
        for m in rwf.get(a, []):
            c = d["d6_" + ARMS[a][1]][te][:, :, 5]; w = m["P"]["test_attn"].astype(float); ok = (c.std(1) > 0) & (w.std(1) > 0)
            att.append(dict(arm=a, seed=m["seed"], clips=int(ok.sum()), mean_rank_correlation_attention_vs_risk=float(np.mean([stats.spearmanr(w[i], c[i])[0] for i in np.where(ok)[0]])) if ok.any() else None,
                            mean_largest_weight=float(w.max(1).mean()), gate_auc_violence=auc(m["P"]["test_gate"], yt)))
    wcsv("05_attention_and_gate.csv", att)
    with open(os.path.join(RES, "RESULTS_SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    log(f"statistics written ({sum(len(v) for v in rwf.values())} RWF runs, {sum(m['dataset']=='sc' for m in R.values())} SC runs)")

if __name__ == "__main__":
    main()
