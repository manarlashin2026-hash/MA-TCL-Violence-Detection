"""Table 3 and Section V-A: agreement of the two raters, and the proximity scores against each of them."""
from shared import *
import pandas as pd

def main():
    F = pd.read_csv(R("analysis_data", "ratings_150_frames.csv")); gr = F.group.values; ug = np.unique(gr); mem = {u: np.where(gr == u)[0] for u in ug}
    r = np.random.default_rng(0); I = [np.concatenate([mem[u] for u in r.choice(ug, len(ug))]) for _ in range(4000)]; one = np.arange(len(F))
    Y1, Y2 = (F.r1 == 1).values, (F.r2 == 1).values          # code 1 = at least two people touching or within arm's reach
    def kappa(a, b):
        po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()); return (po - pe) / (1 - pe) if pe < 1 else np.nan
    print(f"close: rater 1 {Y1.sum()}, rater 2 {Y2.sum()} of {len(F)}; agreement {(Y1 == Y2).mean():.3f}; kappa {kappa(Y1, Y2):.2f}", ci([kappa(Y1[i], Y2[i]) for i in I]).round(2))
    M = {"image-structure proxy": (F.p_paper.values, .35), "person-based p_t": (F.contact_keypoints.values, TAU_P)}
    for who, Y, k in (("rater 1", Y1, np.ones(len(F), bool)), ("rater 2", Y2, np.ones(len(F), bool)), ("both agree", Y1, Y1 == Y2)):
        A = {}
        for name, (s, t) in M.items():
            f = lambda i: auc(s[i[k[i]]], Y[i[k[i]]]); b = np.array([f(i) for i in I]); A[name] = f(one), b; h = s > t
            print(f"{who:11s} {name:22s} AUC {f(one):.2f} [{ci(b)[0]:.2f}, {ci(b)[1]:.2f}]  above threshold / confirmed: {(h & k).sum()} / {(h & Y & k).sum()}  of {(Y & k).sum()} close")
        (a, x), (b, z) = A["person-based p_t"], A["image-structure proxy"]; print(f"{who:11s} difference {a-b:.2f} [{ci(x-z)[0]:.2f}, {ci(x-z)[1]:.2f}]")
    mi = Y1 & Y2 & (F.contact_keypoints.values <= TAU_P); print(f"close for both raters but below the threshold: {mi.sum()} frames, {(F.npeople.values[mi] < 2).sum()} of them with fewer than two people detected")

if __name__ == "__main__":
    main()
