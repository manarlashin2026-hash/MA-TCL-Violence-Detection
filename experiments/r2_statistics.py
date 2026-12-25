"""Round 2, part C. Primary: contact minus none, macro-F1, 5-fold cross-validation over all RWF-2000 clips, 3 repeats."""
from common import *
import csv
from scipy import stats
from s5_statistics import metrics, wcsv
from r2_train import ARMS2
PAIRS = [("contact", "none"), ("contact", "motion"), ("motion", "none"), ("orig", "none"), ("contact", "orig")]

def main():
    d = np.load(D("features", "descriptors.npz")); y = np.load(D("features", "clips.npz"))["label"]; R = [(jload(f), dict(np.load(os.path.join(os.path.dirname(f), "predictions.npz")))) for f in glob.glob(D("runs2", "*", "metrics.json"))]; md = ["# Round 2 results (written automatically)", ""]; rng = np.random.default_rng(0)
    for kind, title in (("cv", "5-fold cross-validation, every clip tested, 3 repeats"), ("official", "Official test set, 400 clips, 5 seeds")):
        P, Q, use = {}, {}, {}
        for m, p in R:
            if m["kind"] == kind:
                k = m["repeat"] if kind == "cv" else m["seed"]; P.setdefault((m["arm"], k), []).append((p["idx"], p["prob"], p["tcl_prob"])); use.setdefault(m["arm"], []).append(m["decisions_changed_when_shuffled"])
        full = max([sum(len(a[0]) for a in v) for v in P.values()] or [0]); T = {k: tuple(np.concatenate([a[i] for a in v]) for i in range(3)) for k, v in P.items()}; T = {k: tuple(x[np.argsort(v[0])] for x in v) for k, v in T.items() if len(v[0]) == full}
        reps = sorted(set.intersection(*[{k[1] for k in T if k[0] == a} for a in ARMS2])) if T else []
        if not reps:
            continue
        idx = T[("none", reps[0])][0]; yy = y[idx]; rows = []
        for a in ARMS2:
            for r in reps:
                rows.append(dict(arm=a, repeat_or_seed=r, clips=len(idx), **metrics(yy, T[(a, r)][1]), tcl_head_alone_auc=auc(T[(a, r)][2], yy) if a != "none" else ""))
        wcsv(f"../results2/{kind}_every_repeat.csv", rows); md += [f"## {title} ({len(idx)} clips)", "", "| Model | Acc. | Macro-F1 | Recall | Specificity | FP | FN | ROC-AUC | TCL branch alone, AUC | decisions changed when TCL is shuffled |", "|---|---|---|---|---|---|---|---|---|---|"]
        for a in ARMS2:
            v = [r for r in rows if r["arm"] == a]; g = lambda k, s=100: f"{s*np.mean([r[k] for r in v]):.2f} ± {s*np.std([r[k] for r in v], ddof=1) if len(v) > 1 else 0:.2f}"; md.append(f"| {a} | {g('accuracy')} | {g('macro_f1')} | {g('recall')} | {g('specificity')} | {g('FP',1)} | {g('FN',1)} | {g('roc_auc')} | {g('tcl_head_alone_auc') if a != 'none' else '-'} | {100*np.mean(use[a]):.2f}% |")
        ug, gi = np.unique(d["group"][idx], return_inverse=True); B = 5000 if not SMOKE else 100; W = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[gi] for _ in range(B)]).astype(np.float32); pos, neg = (yy == 1).astype(np.float32), (yy == 0).astype(np.float32); p, n = W @ pos, W @ neg; f = lambda a, b, c: 2 * a / np.maximum(2 * a + b + c, 1)
        def bt(a, S):
            o = []
            for r in reps:
                h = (T[(a, r)][1] > .5).astype(np.float32); tp, fp = W @ (h * pos), W @ (h * neg); fn, tn = p - tp, n - fp; o.append((.5 * (f(tp, fp, fn) + f(tn, fn, fp)), (tp + tn) / (p + n), tn / np.maximum(n, 1), tp / np.maximum(p, 1)))
            return np.take_along_axis(np.array(o), S[:, None, :], 0).mean(0)
        comp = []
        for i, (a, b) in enumerate(PAIRS):
            S = rng.integers(0, len(reps), (len(reps), B)); x = 100 * (bt(a, S) - bt(b, S)); row = dict(comparison=f"{a} minus {b}", role="primary" if i == 0 and kind == "cv" else "secondary")
            for q, k in enumerate(("macro_f1", "accuracy", "specificity", "recall")):
                e = 100 * np.mean([metrics(yy, T[(a, r)][1])[k] - metrics(yy, T[(b, r)][1])[k] for r in reps]); row.update({k + "_diff": e, k + "_low": float(np.quantile(x[q], .025)), k + "_high": float(np.quantile(x[q], .975))})
            row["bootstrap_p_macro_f1"] = float(min(1, 2 * min((x[0] <= 0).mean(), (x[0] >= 0).mean()))); comp.append(row)
        wcsv(f"../results2/{kind}_comparisons.csv", comp); md += ["", "| Comparison | Role | ΔMacro-F1 [95% CI] | p (uncorrected) | ΔSpecificity [95% CI] | ΔRecall [95% CI] |", "|---|---|---|---|---|---|"] + [f"| {r['comparison']} | {r['role']} | {r['macro_f1_diff']:+.2f} [{r['macro_f1_low']:+.2f}, {r['macro_f1_high']:+.2f}] | {r['bootstrap_p_macro_f1']:.3f} | {r['specificity_diff']:+.2f} [{r['specificity_low']:+.2f}, {r['specificity_high']:+.2f}] | {r['recall_diff']:+.2f} [{r['recall_low']:+.2f}, {r['recall_high']:+.2f}] |" for r in comp] + [""]
    with open(D("results2", "ROUND2_SUMMARY.md"), "w", encoding="utf-8") as h:
        h.write("\n".join(md))
    log("round 2 statistics written")

if __name__ == "__main__":
    main()
