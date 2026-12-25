"""Tables 5 to 7 and Section VI-C, recomputed from the stored predictions. The paired tests are in experiments/s5_statistics.py and
experiments/r2_statistics.py; their output is in results/05_rwf_comparisons.csv and results/round2/*_comparisons.csv."""
from shared import *
from sklearn.metrics import f1_score, roc_auc_score
K = ("accuracy", "macro-F1", "recall", "specificity", "FP", "FN", "AUC")

def m(p, Y):
    h = p > .5; return [100 * (h == (Y == 1)).mean(), 100 * f1_score(Y, h, average="macro"), 100 * h[Y == 1].mean(), 100 * (~h[Y == 0]).mean(), (h & (Y == 0)).sum(), (~h & (Y == 1)).sum(), 100 * roc_auc_score(Y, p)]

def show(name, v):
    v = np.array(v, float); print(f"  {name:10s}", "  ".join(f"{k} {a:.2f}±{s:.2f}" for k, a, s in zip(K, v.mean(0), v.std(0, ddof=1))))

def main():
    print("Table 5. SC-Fight-300, 5-fold cross-validation, 2 repeats")
    for a in ("P-none", "P-orig", "S-none", "S-motion", "S-contact"):
        show(a, [m(p[sc], y[sc]) for p in sc_probabilities(a)])
    print("Table 6. Protocol A, 10 seeds")
    for a in ("P-none", "P-orig", "P-motion", "P-contact", "S-none", "S-motion", "S-contact"):
        v = []
        for s in range(42, 52):
            q = pred("runs", f"rwf_{a}_seed{s}"); v.append(m(q["test_prob"], y[q["test_idx"]]))
        show(a, v)
    print("Table 7. Protocol B, 3 repeats")
    for a in ("none", "motion", "orig", "contact"):
        show(a, [m(p[rwf], y[rwf]) for p in cv_probabilities(a)])
    print("Table 7. Protocol C, 5 seeds")
    for a in ("none", "motion", "orig", "contact"):
        v = []
        for s in range(42, 47):
            q = pred("runs2", f"official_{a}_seed{s}"); v.append(m(q["prob"], y[q["idx"]]))
        show(a, v)
    ch, ac, w = [], [], []
    for r in range(3):
        for f in range(5):
            q = pred("runs2", f"cv_contact_rep{r}_fold{f}"); L = y[q["idx"]] == 1; h = q["prob"] > .5; k = q["prob_shuffled"] > .5; ch.append((k != h).mean()); ac.append((k == L).mean() - (h == L).mean()); w.append(q["attn"].astype(float).max(1))
    w = np.concatenate(w); print(f"Section VI-C. TCL exchanged between clips: {100*np.mean(ch):.1f}% of decisions change, accuracy {100*np.mean(ac):+.1f} points; largest attention weight {w.mean():.2f}, 5th to 95th percentile {np.quantile(w, .05):.2f} to {np.quantile(w, .95):.2f}")

if __name__ == "__main__":
    main()
