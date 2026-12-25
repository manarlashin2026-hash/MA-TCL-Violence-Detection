"""Stage 6. How much do the hand-set weights and thresholds matter? Trained models are kept; only the descriptor is recomputed.
Also: descriptors shuffled between test clips, which shows whether a model uses its descriptor at all."""
from common import *
os.environ["HF_HUB_OFFLINE"] = "1"
import csv, torch
from sklearn.metrics import f1_score
from model import load_backbone, MATCL

def main():
    out = os.path.join(RES, "06_sensitivity_models.csv"); z = np.load(D("features", "clips.npz")); d = np.load(D("features", "descriptors.npz")); y = z["label"]; te, tr = d["test"], d["train"]; vid = np.load(D("features", "video_index.npy"))
    ch = jload(os.path.join(RES, "03_descriptor_screening.json"))["chosen"]; C, Mg = z["comp"], d["Mg"]; Pc, Mc = d["Pc"], d["Mc"]; tc, tm = ch["tau_contact"], ch["tau_motion"]
    both = lambda P, M, a, b: (tcl16(P, M, a, b), seg6(P, M, a, b)); V = {"P-orig": {"as published": both(proximity_orig(C), Mg, TAU_P, TAU_M), "proximity term removed": both(np.ones_like(Mg), Mg, TAU_P, TAU_M)}, "S-contact": {"as chosen": both(Pc, Mc, tc, tm)}}
    for s in (.5, .75, 1.25, 1.5):
        V["P-orig"][f"w_e x{s}"] = both(proximity_orig(C, we=W_EDGE * s), Mg, TAU_P, TAU_M); V["P-orig"][f"w_v x{s}"] = both(proximity_orig(C, wv=W_TEX * s), Mg, TAU_P, TAU_M); V["P-orig"][f"w_h x{s}"] = both(proximity_orig(C, wh=W_ENT * s), Mg, TAU_P, TAU_M)
        V["P-orig"][f"tau_p x{s}"] = both(proximity_orig(C), Mg, TAU_P * s, TAU_M); V["P-orig"][f"tau_m x{s}"] = both(proximity_orig(C), Mg, TAU_P, TAU_M * s); V["S-contact"][f"tau_motion x{s}"] = both(Pc, Mc, tc, tm * s)
    for t in (.4, .5, .7, .8):
        V["S-contact"][f"tau_contact {t}"] = both(Pc, Mc, t, tm)
    # descriptor-level sweep, training clips, no network
    yt = y[tr]; rs = lambda P, M, a, b: auc(((P > a) & (M > b)).mean(1)[tr], yt)
    rows = [dict(descriptor="paper", tau_p=a, tau_m=b, risk_score_auc=rs(proximity_orig(C), Mg, a, b)) for a in (0, .2, .25, .3, .35, .4, .45, .5) for b in (.03, .05, .08, .1, .12, .15, .2, .25)] + [dict(descriptor="contact", tau_p=a, tau_m=tm * s, risk_score_auc=rs(Pc, Mc, a, tm * s)) for a in (0, .2, .4, .5, .6, .7, .8, .95) for s in (.25, .5, .75, 1, 1.25, 1.5, 2)]
    def w(p, r):
        if r:
            with open(p, "w", newline="", encoding="utf-8-sig") as f:
                q = csv.DictWriter(f, fieldnames=list(r[0])); q.writeheader(); q.writerows(r)
    w(os.path.join(RES, "06_sensitivity_descriptor.csv"), rows)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; tok = np.load(os.path.join(CACHE, "tokens_block9.npy"), mmap_mode="r"); res = []; amp = dict(device_type=dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16)
    for arm, vs in V.items():
        for seed in SEEDS:
            p = os.path.join(RUNS, f"rwf_{arm}_seed{seed}", "weights_fp16.pt")
            if not os.path.exists(p):
                continue
            m = MATCL(load_backbone(), ARMS[arm][0]); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); m = m.float().to(dev).eval(); ref = None
            with torch.no_grad():
                with torch.autocast(**amp):
                    S = torch.cat([m.video(torch.from_numpy(np.stack([tok[vid[i]] for i in te[s:s + 8]])).to(dev).float()) for s in range(0, len(te), 8)]).float()
                def run(a, b):
                    with torch.autocast(**amp):
                        return m.head(S, torch.from_numpy(a).to(dev), torch.from_numpy(b).to(dev)).float().argmax(1).cpu().numpy()
                for name, (a, b) in vs.items():
                    h = run(a[te], b[te]); ref = h if ref is None else ref; res.append(dict(arm=arm, seed=seed, variant=name, accuracy=float((h == y[te]).mean()), macro_f1=float(f1_score(y[te], h, average="macro")), FP=int(((h == 1) & (y[te] == 0)).sum()), decisions_changed=int((h != ref).sum())))
                a, b = next(iter(vs.values())); q = [run(a[te][o], b[te][o]) for o in (np.random.default_rng(k).permutation(len(te)) for k in range(20))]
                res.append(dict(arm=arm, seed=seed, variant="descriptor shuffled between clips (mean of 20)", accuracy=float(np.mean([(h == y[te]).mean() for h in q])), macro_f1=float(np.mean([f1_score(y[te], h, average="macro") for h in q])), FP=float(np.mean([((h == 1) & (y[te] == 0)).sum() for h in q])), decisions_changed=float(np.mean([(h != ref).sum() for h in q]))))
            del m, S
    w(out, res); log(f"sensitivity written ({len(res)} rows)")

if __name__ == "__main__":
    main()
