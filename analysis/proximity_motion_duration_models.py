"""Section V-B: what proximity, motion, and duration each add to a logistic model. Fitted on 1,379 RWF-2000 clips, applied unchanged to
608 other RWF-2000 clips and 283 SC-Fight-300 clips. Outcomes: the label, and whether the video model without TCL is wrong."""
from shared import *
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def sets(P, tp, M, tm):
    J = (P > tp) & (M > tm); p = np.c_[P.mean(1), (P > tp).mean(1)]; m = np.c_[M.mean(1), (M > tm).mean(1)]; j = np.c_[J.mean(1), (P * M).mean(1), longest_run(J) / 16]; return p, m, j

def report(title, S, pairs, none, scp, seed, errors=True):
    fit = {k: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], y[tr]).decision_function(X) for k, X in S.items()}; K = list(S)
    for dn, ids, pn in (("RWF-2000, 608 clips", held, none), ("SC-Fight-300, 283 clips", sc283, scp)):
        L = y[ids] == 1; W = [np.ones(len(ids))] + boot(ids, 3000, seed); Z = {"label": np.array([[auc(fit[k][ids], L, w) for k in K] for w in W])}
        if errors:
            E = [(p[ids] > .5) != L for p in pn]; s = [np.where(p[ids] > .5, 1, -1) for p in pn]; Z["error of the video model"] = np.array([[np.mean([auc(-a * fit[k][ids], e, w) for a, e in zip(s, E)]) for k in K] for w in W])
        for on, A in Z.items():
            print(f"\n{title} | {dn} | AUC for {on}:", {k: round(float(A[0, i]), 3) for i, k in enumerate(K)})
            for a, b in pairs:
                x = A[:, K.index(a)] - A[:, K.index(b)]; print(f"   {a} minus {b}: {x[0]:+.3f} [{ci(x[1:])[0]:+.3f}, {ci(x[1:])[1]:+.3f}]")

def main():
    none, scp = cv_probabilities("none"), sc_probabilities(); seen = (d["npeople"] >= 2).astype(float)
    for mn, M, tm in (("whole-frame motion", d["Mg"], TAU_M), ("pair speed", d["Mc"], TAU_V)):
        p, m, j = sets(d["Pc"], TAU_P, M, tm); q, _, i = sets(seen, .5, M, tm)
        report(mn, {"P": p, "M": m, "P+M": np.c_[p, m], "P+M+joint": np.c_[p, m, j], "two visible+M+joint": np.c_[q, m, i]}, (("P+M+joint", "P"), ("P+M+joint", "M"), ("P+M+joint", "P+M"), ("P+M+joint", "two visible+M+joint")), none, scp, 1)
        hp, hm = d["Pc"] > TAU_P, M > tm; J = hp & hm; f = lambda *x: np.column_stack(x).astype(float); pm, mm = d["Pc"].mean(1), M.mean(1); rj = longest_run(J)
        report(mn + ", duration", {"full": f(pm, mm, J.mean(1), rj), "without P": f(mm, hm.mean(1), longest_run(hm)), "without M": f(pm, hp.mean(1), longest_run(hp)), "without duration": f(pm, mm, J.mean(1)), "joint frames": f(J.sum(1)), "joint frames+run": f(J.sum(1), rj)},
               (("full", "without P"), ("full", "without M"), ("full", "without duration"), ("joint frames+run", "joint frames")), none, scp, 1, errors=False)

if __name__ == "__main__":
    main()
