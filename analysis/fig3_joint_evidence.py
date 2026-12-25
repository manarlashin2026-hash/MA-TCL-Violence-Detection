"""Fig. 3 and Section V-B: proximity, motion, and duration against the clip label, on clips that were not used to define the measure."""
from shared import *
plt = style(); BINS = [(0, 0), (1, 2), (3, 5), (6, 16)]; CELL = ((0, 0), (0, 1), (1, 0), (1, 1))

def table(ids, M, tm):
    hp, hm = (d["Pc"][ids] > TAU_P).mean(1) >= .25, (M[ids] > tm).mean(1) >= .25; L = (y[ids] == 1).astype(float); K = [(hp == a) & (hm == b) for a, b in CELL]
    def f(w):
        v = [(w * L * k).sum() / max((w * k).sum(), 1e-9) for k in K]; return v + [v[3] - v[1], v[3] - v[2], v[3] - v[1] - v[2] + v[0]]
    return [int(k.sum()) for k in K], np.array(f(np.ones(len(ids)))), ci([f(w) for w in boot(ids, 4000, 2)])

def duration(ids, m):
    n = longest_run(m[ids]); L = y[ids] == 1; W = boot(ids, 3000, 3); o = []
    for a, b in BINS:
        k = (n >= a) & (n <= b); o.append((int(k.sum()), L[k].mean(), *ci([(w * k * L).sum() / max((w * k).sum(), 1e-9) for w in W])))
    return np.array(o)

def main():
    T = {}
    for mn, M, tm in (("whole-frame motion m_t", d["Mg"], TAU_M), ("pair speed v_t", d["Mc"], TAU_V)):
        for dn, ids in (("RWF-2000, 608 clips", held), ("SC-Fight-300, 283 clips", sc283)):
            T[mn[:5], dn] = n, v, e = table(ids, M, tm); print(f"{mn} | {dn}")
            for i, k in enumerate(("neither", "motion only", "proximity only", "both", "both - motion only", "both - proximity only", "interaction")):
                print(f"   {k:22s} {100*v[i]:6.1f} [{100*e[0, i]:.1f}, {100*e[1, i]:.1f}]" + (f"  n = {n[i]}" if i < 4 else ""))
    J = duration(held, (d["Pc"] > TAU_P) & (d["Mg"] > TAU_M)); P = duration(held, d["Pc"] > TAU_P); print("longest run 0, 1-2, 3-5, 6-16 (clips, share, interval)\n joint", J.round(3).tolist(), "\n proximity", P.round(3).tolist())
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.95, 2.45), layout="constrained", gridspec_kw=dict(width_ratios=[1.15, 1]))
    for k, (dn, col, mk, fc) in enumerate((("RWF-2000, 608 clips", C1, "o", C1), ("SC-Fight-300, 283 clips", C2, "s", "white"))):
        n, v, e = T["whole", dn]; v, e = 100 * v[:4], 100 * e[:, :4]; x = np.arange(4) + (-.14 if k == 0 else .14); a.errorbar(x, v, yerr=[v - e[0], e[1] - v], fmt=mk, color=col, mfc=fc, ms=5, lw=1.1, capsize=2, label=dn)
        for i in range(4):
            a.text(x[i] + (-.07 if k == 0 else .08), v[i] + (2.5 if abs(v[i] - 50) < 3 else 0), n[i], ha="right" if k == 0 else "left", va="center", fontsize=7, color="#444444")
    a.axhline(50, color="#999999", lw=.7, ls=":"); a.set_xticks(range(4), ["Neither", "Motion\nonly", "Proximity\nonly", "Proximity\nand motion"]); a.set_xlim(-.55, 3.55); a.legend(loc="lower right")
    for k, (lab, q, col, mk, fc, ls) in enumerate((("Proximity and motion together", J, C1, "o", C1, "-"), ("Proximity, any motion", P, C3, "D", "white", "--"))):
        v, lo, hi = 100 * q[:, 1:].T; b.errorbar(np.arange(4) + (-.06 if k == 0 else .06), v, yerr=[v - lo, hi - v], fmt=mk, ls=ls, color=col, mfc=fc, ms=5, lw=1.1, capsize=2, label=lab)
    b.set_xticks(range(4), ["0", "1–2", "3–5", "6–16"]); b.set_xlabel("Longest run (sampled frames of 16)"); b.set_xlim(-.4, 3.4); b.legend(loc="lower right")
    for q, t in ((a, "(a)"), (b, "(b)")):
        q.set_ylim(0, 100); q.set_ylabel("Violent clips (%)"); q.set_title(t, loc="left")
    fig.savefig(os.path.join(OUT, "fig3_joint_evidence.pdf")); plt.close(fig)

if __name__ == "__main__":
    main()
