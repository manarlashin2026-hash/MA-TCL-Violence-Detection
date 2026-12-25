"""Table 8, Fig. 4, and Section VI-D: the decisions of the network trained without TCL are checked against the Risk Score.
The rule was fixed in protocols/PROTOCOL_ROUND2.md before the data were read: an alarm is unsupported if phi_r = 0; a clip called
non-violent is questionable if phi_r >= 0.25."""
from shared import *
plt = style(); joint = lambda P=d["Pc"], tp=TAU_P, V=d["Mc"], tv=TAU_V: ((P > tp) & (V > tv)).mean(1); div = lambda a, b: a / max(b, 1e-9)

def shares(w, P, ev, L):
    """Error rates: unsupported alarms, supported alarms, questionable negatives, other negatives; mean over repeats."""
    o = []
    for p in P:
        h = p > .5; q = ev == 0; k = ev >= .25; S = lambda m: (w * m).sum()
        o.append((div(S(h & q & (L == 0)), S(h & q)), div(S(h & ~q & (L == 0)), S(h & ~q)), div(S(~h & k & (L == 1)), S(~h & k)), div(S(~h & ~k & (L == 1)), S(~h & ~k))))
    return np.mean(o, 0)

def test(name, ids, P, ev=None, n=10000, seed=11, W=None, loud=True):
    e = (joint() if ev is None else ev)[ids]; L = y[ids]; a = shares(np.ones(len(ids)), P, e, L); W = boot(ids, n, seed) if W is None else W; b = np.array([shares(w, P, e, L) for w in W]); D = np.c_[b[:, 0] - b[:, 1], b[:, 2] - b[:, 3]]; q = 100 * ci(D, .975)
    N = [np.mean([k.sum() for k in m]) for m in zip(*[((p > .5) & (e == 0), (p > .5) & (e > 0), (p <= .5) & (e >= .25), (p <= .5) & (e < .25)) for p in P])]
    print(f"{name}: alarms {100*a[0]:.1f}% vs {100*a[1]:.1f}%, difference {100*(a[0]-a[1]):.1f} [{q[0,0]:.1f}, {q[1,0]:.1f}]; negatives {100*a[2]:.1f}% vs {100*a[3]:.1f}%, difference {100*(a[2]-a[3]):.1f} [{q[0,1]:.1f}, {q[1,1]:.1f}]; clips per group {np.round(N, 1).tolist()}")
    return a, ci(b)

def ranking(ids, P, D, title, W):
    """AUC for finding the errors of the video model: contradiction by a descriptor, or low confidence."""
    L = y[ids] == 1; s = np.log(np.clip(P, 1e-6, 1 - 1e-6) / (1 - np.clip(P, 1e-6, 1 - 1e-6))); E = [(x > 0) != L for x in s]; X = {"model confidence": [-abs(x) for x in s], **{k: [-np.sign(x) * v for x, v in zip(s, V)] for k, V in D.items()}}
    f = lambda w: np.array([np.mean([auc(x, e, w) for x, e in zip(v, E)]) for v in X.values()]); one = f(np.ones(len(ids))); B = np.array([f(w) for w in W]); K = list(X); print(f"\n{title}: AUC for errors", {k: round(float(v), 3) for k, v in zip(K, one)})
    for k in K:
        if k != "TCL":
            i, j = K.index("TCL"), K.index(k); q = ci(B[:, i] - B[:, j]); print(f"   TCL minus {k}: {one[i]-one[j]:.3f} [{q[0]:.3f}, {q[1]:.3f}]")
    return X, E

def main():
    none = cv_probabilities("none")[:, tr]; own = sc_probabilities()[:, sc]; ten = []
    for s in range(42, 52):
        q = pred("runs", f"rwf_P-none_seed{s}"); p = np.full(len(y), np.nan); p[q["sc_idx"]] = q["sc_prob"]; ten.append(p[sc283])
    print("Table 8 (97.5% intervals)"); A = test("RWF-2000, 1,379 clips", tr, none); B = test("SC-Fight-300, trained on SC-Fight-300", sc, own, n=6000, seed=3); test("SC-Fight-300, trained on RWF-2000", sc283, np.array(ten), n=3000, seed=3)
    print("\nOther thresholds, and the previous score, RWF-2000"); W5 = boot(tr, 3000, 5)
    for nm, e in (("tau_p 0.5", joint(tp=.5)), ("tau_p 0.7", joint(tp=.7)), ("tau_v x 0.5", joint(tv=.0435)), ("tau_v x 1.5", joint(tv=.13)), ("image-structure proxy and whole-frame motion", joint(d["Po"], .35, d["Mg"], TAU_M))):
        test("  " + nm, tr, none, e, W=W5[:1500])
    # class scores of descriptors, always fitted without the clips being scored
    inv = -np.ones(len(y), int); inv[tr] = np.arange(len(tr)); D = {"TCL": np.zeros((3, len(tr))), "whole-frame motion": np.zeros((3, len(tr)))}
    for r in range(3):
        for f in range(5):
            te = pred("runs2", f"cv_none_rep{r}_fold{f}")["idx"]; fit = np.setdiff1d(rwf, te); k = te[inv[te] >= 0]
            for n, q in (("TCL", "d16_contact"), ("whole-frame motion", "d16_motion")):
                D[n][r, inv[k]] = logistic().fit(d[q][fit], y[fit]).decision_function(d[q][k])
    W = boot(tr, 3000, 11); X, E = ranking(tr, none, D, "RWF-2000, 1,379 clips", W)
    z = lambda x: (x - x.mean()) / x.std(); sg = np.where(none > .5, 1, -1); dis = [-sg[r] * (np.delete(none, r, 0).mean(0) - .5) for r in range(3)]; com = [z(a) + z(-sg[r] * D["TCL"][r]) for r, a in enumerate(dis)]
    f = lambda w: np.array([np.mean([auc(v[r], E[r], w) for r in range(3)]) for v in (dis, com)]); one = f(np.ones(len(tr))); q = np.array([f(w) for w in W5]); q = ci(q[:, 1] - q[:, 0]); print(f"   two other networks {one[0]:.3f}, with TCL {one[1]:.3f}, gain {one[1]-one[0]:.3f} [{q[0]:.3f}, {q[1]:.3f}]")
    def found(x, e, share, w):
        i = np.argsort(-x, kind="stable"); m = np.cumsum(w[i]) <= share * w.sum(); return (w[i] * e[i] * m).sum() / (w * e).sum()
    for k in (.1, .2):
        h = lambda w: [np.mean([found(x, e, k, w) for x, e in zip(X[n], E)]) for n in ("TCL", "model confidence")]; a = h(np.ones(len(tr))); b = np.array([h(w) for w in W5]); q = ci(b[:, 0] - b[:, 1]); print(f"   reviewing {100*k:.0f}% of clips finds: TCL {100*a[0]:.0f}%, confidence {100*a[1]:.0f}%, difference interval [{100*q[0]:.0f}, {100*q[1]:.0f}]")
    # SC-Fight-300: descriptor score cross-fitted over source groups
    from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import StratifiedGroupKFold; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
    q = np.zeros(300)
    for s in range(4):
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(sc, y[sc], g[sc]):
            q[b] += make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=5000)).fit(d["d16_contact"][sc[a]], y[sc[a]]).decision_function(d["d16_contact"][sc[b]]) / 4
    ranking(sc, own, {"TCL": [q, q]}, "SC-Fight-300", boot(sc, 6000, 3)[:2000])
    # ---- Fig. 4
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.95, 2.4), layout="constrained", gridspec_kw=dict(width_ratios=[1.25, 1])); x0 = np.array([0, 1, 2.5, 3.5]); o = [0, 1, 3, 2]
    for k, (nm, (v, e), col, mk, fc) in enumerate((("RWF-2000, 1,379 clips", A, C1, "o", C1), ("SC-Fight-300, 300 clips", B, C2, "s", "white"))):
        v, e = 100 * v[o], 100 * e[:, o]; a.errorbar(x0 + (-.12 if k == 0 else .12), v, yerr=[v - e[0], e[1] - v], fmt=mk, color=col, mfc=fc, ms=5, lw=1.1, capsize=2, label=nm)
    a.set_xticks(x0, ["$\\phi_r=0$", "$\\phi_r>0$", "$\\phi_r<0.25$", "$\\phi_r\\geq 0.25$"]); a.set_ylim(0, 60); a.set_xlim(-.5, 4); a.set_ylabel("Wrong decisions (%)"); a.axvline(1.75, color="#BBBBBB", lw=.7); a.legend(loc="upper right")
    for x, t in ((.5, "Model says violence"), (3, "Model says non-violence")):
        a.text(x, -.17, t, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=7.5)
    G = np.linspace(0, 1, 101)
    for n, l, col, ls in (("TCL", "TCL descriptor", C1, "-"), ("model confidence", "Model confidence", C2, "--"), ("whole-frame motion", "Whole-frame motion", C3, "-.")):
        v = np.mean([np.r_[0, np.cumsum(e[np.argsort(-x, kind="stable")])][[int(q * len(tr)) for q in G]] / e.sum() for x, e in zip(X[n], E)], 0); b.plot(100 * G, 100 * v, color=col, ls=ls, lw=1.4, label=l)
    b.plot([0, 100], [0, 100], color="#999999", lw=.7, ls=":", label="Random order"); b.set_xlabel("Clips reviewed (%)"); b.set_ylabel("Model errors found (%)"); b.set_xlim(0, 100); b.set_ylim(0, 101); b.legend(loc="lower right"); a.set_title("(a)", loc="left"); b.set_title("(b)", loc="left")
    fig.savefig(os.path.join(OUT, "fig4_check.pdf")); plt.close(fig)

if __name__ == "__main__":
    main()
