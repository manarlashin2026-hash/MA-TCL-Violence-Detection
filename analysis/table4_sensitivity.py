"""Table 4 and Section V-C: AUC of the Risk Score on the 1,379 training clips when weights and thresholds change."""
from shared import *

def main():
    TV = .0868533020691081; phi = lambda P, a, M, b: auc(((P > a) & (M > b)).mean(1)[tr], y[tr]); C, Mg = c["comp"], d["Mg"]
    print("image-structure proxy, chosen values", round(phi(proximity_orig(C), .35, Mg, TAU_M), 3))
    for k, v in (("we", .008), ("wv", .4), ("wh", .3)):
        print("  weight", k, {s: round(phi(proximity_orig(C, **{k: v * s}), .35, Mg, TAU_M), 3) for s in (.5, .75, 1.25, 1.5)})
    print("person-based descriptor, rows tau_p, columns factor on tau_v")
    for a in (.4, .5, .6, .7, .8):
        print("  ", a, {s: round(phi(d["Pc"], a, d["Mc"], TV * s), 3) for s in (.5, .75, 1, 1.25, 1.5)})
    print("motion weight lambda_d", {l: round(phi(d["Pc"], TAU_P, l * c["md"] + (1 - l) * c["mf"], TAU_M), 3) for l in (0, .2, .3, .4, .5, .6, .8, 1)})
    old = (d["Po"][rwf] > .35) & (Mg[rwf] > TAU_M); print("correlation of the previous Risk Score with the share of frames above tau_m:", round(np.corrcoef(old.mean(1), (Mg[rwf] > TAU_M).mean(1))[0, 1], 2))
    one = np.ones_like(Mg); F = [logistic().fit(X[tr], y[tr]).decision_function(X) for X in (tcl16(d["Pc"], Mg, TAU_P, TAU_M), tcl16(one, Mg, TAU_P, TAU_M))]
    for n, i in (("RWF-2000, 608 clips", held), ("SC-Fight-300, 283 clips", sc283)):
        L = y[i] == 1; f = lambda w: auc(F[0][i], L, w) - auc(F[1][i], L, w); q = ci([f(w) for w in boot(i, 3000, 1)]); print(f"gain of Phi(p,m) over Phi(1,m), fitted on the training clips, {n}: {f(np.ones(len(i))):.3f} [{q[0]:.3f}, {q[1]:.3f}]")
    for n, i in (("RWF-2000", rwf), ("SC-Fight-300", sc)):
        for k, v in (("proxy > 0.35", d["Po"] > .35), ("p_t > 0.6", d["Pc"] > TAU_P), ("m_t > 0.15", Mg > TAU_M), ("v_t > tau_v", d["Mc"] > TV)):
            print(f"share of frames, {n}, {k}: violent {v[i[y[i] == 1]].mean():.3f}, non-violent {v[i[y[i] == 0]].mean():.3f}")

if __name__ == "__main__":
    main()
