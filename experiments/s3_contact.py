"""Stage 3 (CPU). Splits, person-based contact scores, and the no-training test of every descriptor.
The contact definition is chosen on TRAINING clips only and then locked; validation and test clips play no part."""
from common import *
import re
from scipy.optimize import linear_sum_assignment  # noqa: F401  (scipy presence check)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def components(n, pairs):
    p = list(range(n))
    def f(a):
        while p[a] != a:
            p[a] = p[p[a]]; a = p[a]
        return a
    for a, b in pairs:
        p[f(a)] = f(b)
    return np.array([f(i) for i in range(n)])

def thumb_dist(T, block=200):
    """Mean absolute grey-level difference between clips over 16 tiny frames (0-255)."""
    X = T.reshape(len(T), -1).astype(np.float32); D_ = np.zeros((len(X), len(X)), np.float32)
    for i in range(len(X)):
        D_[i] = np.abs(X - X[i]).mean(1)
    return D_

def clip_contact(f):
    """Per frame: closest / most active pair of people. Returns p_box, p_kpt (0-1) and local speed (body heights / s)."""
    z = np.load(f); box, kpt, fr, flow, (H, W), fps = z["box"], z["kpt"], z["frame"].astype(int), z["flow"].astype(np.float32), z["hw"], float(z["fps"])
    pb, pk, v, npeople, vg = np.zeros(16), np.zeros(16), np.zeros(16), np.zeros(16), np.zeros(16)
    gh, gw = flow.shape[1:3]; sy, sx = gh / H, gw / W
    for t in range(16):
        q = fr == t; B, K = box[q], kpt[q]; npeople[t] = len(B); fl = flow[t]; mask = np.zeros((gh, gw), bool)
        cells = []
        for x1, y1, x2, y2, _ in B:
            c = (int(y1 * sy), max(int(np.ceil(y2 * sy)), int(y1 * sy) + 1), int(x1 * sx), max(int(np.ceil(x2 * sx)), int(x1 * sx) + 1)); cells.append(c); mask[c[0]:c[1], c[2]:c[3]] = True
        bg = fl[~mask] if (~mask).sum() > 20 else fl.reshape(-1, 2)
        mag = np.linalg.norm(fl - np.median(bg, 0), axis=2)          # camera motion removed
        h = B[:, 3] - B[:, 1] if len(B) else np.zeros(0)
        if len(B):
            vg[t] = max(mag[c[0]:c[1], c[2]:c[3]].mean() * fps / max(hh, 1) for c, hh in zip(cells, h))
        best = -1
        for i in range(len(B)):
            for j in range(i + 1, len(B)):
                if min(h[i], h[j]) / max(h[i], h[j], 1e-6) < HEIGHT_RATIO:
                    continue
                mh = (h[i] + h[j]) / 2
                dx = max(0, max(B[i, 0], B[j, 0]) - min(B[i, 2], B[j, 2])); dy = max(0, max(B[i, 1], B[j, 1]) - min(B[i, 3], B[j, 3]))
                a = np.clip(1 - np.hypot(dx, dy) / mh, 0, 1); b = a
                ki, kj = K[i][K[i][:, 2] > KPT_CONF][:, :2], K[j][K[j][:, 2] > KPT_CONF][:, :2]
                if len(ki) and len(kj):
                    b = np.clip(1 - np.linalg.norm(ki[:, None] - kj[None], axis=2).min() / mh, 0, 1)
                y0, y1, x0, x1 = min(cells[i][0], cells[j][0]), max(cells[i][1], cells[j][1]), min(cells[i][2], cells[j][2]), max(cells[i][3], cells[j][3])
                sp = mag[y0:y1, x0:x1].mean() * fps / mh; sc = a * (sp + .01)
                pb[t] = max(pb[t], a); pk[t] = max(pk[t], b)
                if sc > best:
                    best = sc; v[t] = sp
        if best < 0:                                # no pair visible: speed of the fastest person
            v[t] = vg[t]
    return pb, pk, v, vg, npeople

def cv_auc(X, y, g, folds=5):
    s = np.zeros(len(y))
    for a, b in StratifiedGroupKFold(folds, shuffle=True, random_state=SPLIT_SEED).split(X, y, g):
        s[b] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[a], y[a]).decision_function(X[b])
    return s

def youden(s, y):
    c = np.unique(np.quantile(s, np.linspace(.02, .98, 97))); return float(c[np.argmax([(s[y == 1] > t).mean() - (s[y == 0] > t).mean() for t in c])])

def main():
    if os.path.exists(D("features", "descriptors.npz")) and os.path.exists(os.path.join(RES, "03_descriptor_screening.json")):
        log("stage 3 already done"); return
    z = np.load(os.path.join(FEAT, "clips.npz")); y, sp, ds, src, path = z["label"], z["split"], z["dataset"], z["source"], z["path"]; vid = np.load(os.path.join(FEAT, "video_index.npy")); N = len(y)
    # ---------- duplicates and groups ----------
    T = thumb_dist(z["thumb"]); iu = np.triu_indices(N, 1); same = T[iu] < 1.0
    mi = z["thumb"].astype(np.float32).mean(1).reshape(N, -1); mi = mi - mi.mean(1, keepdims=True); mi /= np.linalg.norm(mi, axis=1, keepdims=True) + 1e-6; corr = (mi @ mi.T)[iu]
    for thr in (6.0, 4.0, 3.0, 2.0, 1.0):           # same scene: alike in level AND layout; tightened if unrelated clips start to chain
        near = (T[iu] < thr) & (corr > .97)
        if np.bincount(components(N, list(zip(iu[0][near], iu[1][near])))).max() <= max(5, .03 * N):
            break
    dup = [(int(a), int(b)) for a, b in zip(iu[0][same], iu[1][same])]; nd = [(int(a), int(b)) for a, b in zip(iu[0][near], iu[1][near])]
    byname = {}
    for i in range(N):
        byname.setdefault((ds[i], src[i]), []).append(i)
    group = components(N, nd + [(v[0], b) for v in byname.values() for b in v[1:]])
    rwf_tr, rwf_te = np.where((ds == "rwf") & (sp == "train"))[0], np.where((ds == "rwf") & (sp == "val"))[0]; sc = np.where(ds == "sc")[0]
    exact = components(N, dup); te_set = set(exact[rwf_te]); drop = np.array([i for i in rwf_tr if exact[i] in te_set], int); keep = np.setdiff1d(rwf_tr, drop)
    k = max(2, round(1 / VAL_FRACTION)) if not SMOKE else 2
    a, b = next(StratifiedGroupKFold(k, shuffle=True, random_state=SPLIT_SEED).split(keep, y[keep], group[keep])); tr, va = keep[a], keep[b]
    near_te = np.array([i for i in rwf_te if group[i] in set(group[tr])], int)
    folds = [[np.asarray(f[1]) for f in StratifiedGroupKFold(SC_FOLDS if not SMOKE else 2, shuffle=True, random_state=SPLIT_SEED + r).split(sc, y[sc], group[sc])] for r in range(SC_REPEATS)]
    sc_overlap = np.array([i for i in sc if group[i] in set(group[np.r_[tr, va]])], int)
    # ---------- frame scores ----------
    Po = proximity_orig(z["comp"]); Mg = .4 * z["md"] + .6 * z["mf"]
    C = [clip_contact(os.path.join(CACHE, "people", f"{i:05d}.npz")) for i in range(vid.max() + 1)]
    pb, pk, v, vg, npl = (np.stack([C[i][q] for i in vid]) for q in range(5))
    sat = float(np.quantile(v[tr][v[tr] > 0], .95)) if (v[tr] > 0).any() else 1.0; Ml = np.clip(v / sat, 0, 1)
    pad = np.pad(pb, ((0, 0), (1, 1)))            # people who grapple are often detected as ONE person, so contact is held for one sampled frame on each side
    ph = np.maximum(pb, np.maximum(pad[:, :-2], pad[:, 2:])); P_, M_ = {"box": pb, "kpt": pk, "hold": ph}, {"global": Mg, "local": Ml}
    # ---------- screening on training clips only ----------
    ytr, g = y[tr], group[tr]; nf = 5 if not SMOKE else 2
    tm = {"global": TAU_M, "local": youden(Ml[tr].ravel(), np.repeat(ytr, 16))}
    cand = {"none+global (motion only)": tcl16(np.ones_like(Mg), Mg, TAU_P, TAU_M), "paper proximity+global": tcl16(Po, Mg, TAU_P, TAU_M)}
    for p in P_:
        for m in M_:
            cand[f"{p}+{m}"] = tcl16(P_[p], M_[m], TAU_CONTACT, tm[m])
    S = {c: cv_auc(X[tr], ytr, g, nf) for c, X in cand.items()}; base = S["none+global (motion only)"]
    joint = {c: cv_auc(np.c_[cand["none+global (motion only)"], X][tr], ytr, g, nf) for c, X in cand.items() if c[:4] != "none"}
    rng = np.random.default_rng(0); ug = np.unique(g); members = {u: np.where(g == u)[0] for u in ug}; boots = []
    for _ in range(1000 if not SMOKE else 20):
        boots.append(np.concatenate([members[u] for u in rng.choice(ug, len(ug))]))
    def ci(s, r):
        d = [auc(s[i], ytr[i]) - auc(r[i], ytr[i]) for i in boots if 0 < ytr[i].sum() < len(i)] or [0.0]; return [float(np.quantile(d, .025)), float(np.quantile(d, .975))]
    table = {c: dict(cv_auc=auc(s, ytr), gain_over_motion=auc(s, ytr) - auc(base, ytr), gain_ci95=ci(s, base)) for c, s in S.items()}
    for c, s in joint.items():
        table[c].update(auc_added_to_motion=auc(s, ytr), added_gain=auc(s, ytr) - auc(base, ytr), added_gain_ci95=ci(s, base))
    single = {n_: auc(x[tr], ytr) for n_, x in {"paper risk score": ((Po > TAU_P) & (Mg > TAU_M)).mean(1), "motion count (no proximity)": (Mg > TAU_M).mean(1), "mean motion": Mg[:, 1:].mean(1),
              "paper mean proximity": Po.mean(1), "contact (box) mean": pb.mean(1), "contact (key points) mean": pk.mean(1), "contact (held) mean": ph.mean(1), "contact risk score, held+local": ((ph > TAU_CONTACT) & (Ml > tm["local"])).mean(1), "contact risk score, box+local": ((pb > TAU_CONTACT) & (Ml > tm["local"])).mean(1),
              "contact risk score, box+global": ((pb > TAU_CONTACT) & (Mg > TAU_M)).mean(1), "contact risk score, key points+local": ((pk > TAU_CONTACT) & (Ml > tm["local"])).mean(1), "local speed, any contact": Ml.mean(1)}.items()}
    pick = max([c for c in cand if c.split("+")[0] in P_], key=lambda c: table[c]["cv_auc"]); pp, mm = pick.split("+")
    np.savez_compressed(D("features", "descriptors.npz"),
        d16_orig=cand["paper proximity+global"], d16_motion=cand["none+global (motion only)"], d16_contact=cand[pick],
        d6_orig=seg6(Po, Mg, TAU_P, TAU_M), d6_motion=seg6(np.ones_like(Mg), Mg, TAU_P, TAU_M), d6_contact=seg6(P_[pp], M_[mm], TAU_CONTACT, tm[mm]),
        Po=Po, Mg=Mg, Pc=P_[pp], Mc=M_[mm], pbox=pb, phold=ph, pkpt=pk, Ml=Ml, speed=v, npeople=npl, train=tr, val=va, test=rwf_te, dropped=drop, near_test=near_te, sc=sc, sc_overlap=sc_overlap, group=group,
        **{f"scfold_{r}_{f}": sc[folds[r][f]] for r in range(SC_REPEATS) for f in range(len(folds[r]))})
    conj = lambda P, M, a, b: (P > a) & (M > b)
    rep = dict(split=dict(train=len(tr), val=len(va), test=len(rwf_te), train_violent=int(y[tr].sum()), val_violent=int(y[va].sum()), test_violent=int(y[rwf_te].sum()), training_clips_removed_as_exact_copies_of_test_clips=[str(path[i]) for i in drop],
                          exact_duplicate_pairs=len(dup), near_duplicate_pairs=len(nd), near_duplicate_threshold=thr, largest_group=int(np.bincount(group).max()), test_clips_with_a_near_duplicate_in_training=len(near_te), sc_clips_resembling_rwf_training=len(sc_overlap)),
               chosen=dict(proximity=pp, motion=mm, tau_contact=TAU_CONTACT, tau_motion=tm[mm], speed_saturation_body_heights_per_s=sat), screening=table, single_feature_auc_train=single,
               detector=dict(frames_with_two_or_more_people_violent=float((npl[tr][ytr == 1] >= 2).mean()), frames_with_two_or_more_people_nonviolent=float((npl[tr][ytr == 0] >= 2).mean()),
                             frames_in_contact_violent=float((pb[tr][ytr == 1] > TAU_CONTACT).mean()), frames_in_contact_nonviolent=float((pb[tr][ytr == 0] > TAU_CONTACT).mean())),
               agreement_of_risk_score_with_motion_count=dict(paper=float(np.corrcoef(conj(Po, Mg, TAU_P, TAU_M).mean(1)[tr], (Mg > TAU_M).mean(1)[tr])[0, 1]),
                             contact=float(np.corrcoef(conj(P_[pp], M_[mm], TAU_CONTACT, tm[mm]).mean(1)[tr], (M_[mm] > tm[mm]).mean(1)[tr])[0, 1])))
    jdump(rep, os.path.join(RES, "03_descriptor_screening.json")); log(json.dumps(rep["split"], ensure_ascii=False)[:600])
    for c, q in table.items():
        log(f"  {c:28s} CV AUC {q['cv_auc']:.3f}  vs motion {q['gain_over_motion']:+.3f} {np.round(q['gain_ci95'],3)}")
    log("chosen:", pick)

if __name__ == "__main__":
    main()
