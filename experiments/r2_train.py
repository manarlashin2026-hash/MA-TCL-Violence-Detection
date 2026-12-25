"""Round 2, part B. The same question with the weaknesses of round 1 removed, so that TCL gets its best chance.
usage: r2_train.py cv <arm> <repeat> <fold>  |  r2_train.py official <arm> <seed>
Changes from round 1, applied to EVERY arm: new layers learn 10 times faster than the pretrained blocks; fixed 12-epoch cosine
schedule and the last epoch is used, so no epoch is selected; descriptor inputs are standardised; the TCL branch has light dropout,
its own auxiliary loss and a direct path to the output. No setting was tuned on test clips."""
from common import *
os.environ["HF_HUB_OFFLINE"] = "1"
import random, torch, torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from model import load_backbone, layer_out
from gentle import TokenFile, batches, start, clear, note, wait_for_ram
from s3_contact import youden

ARMS2 = ["none", "motion", "orig", "contact"]        # contact = motion values + person-based contact values, so contact vs motion isolates contact
EPOCHS2, LR_NEW, AUX, REPEATS2, FOLDS2, SEEDS2 = 12, 5e-4, 0.3, 3, 5, [42, 43, 44, 45, 46]

class Net(nn.Module):
    def __init__(self, bb):
        super().__init__(); self.blocks = nn.ModuleList(bb.encoder.layer[FROZEN:]); self.norm = bb.layernorm
        self.enc = nn.Sequential(nn.Linear(32, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, 256), nn.GELU())
        self.seg = nn.Sequential(nn.Linear(12, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, DIM)); self.attention = nn.MultiheadAttention(DIM, 8, dropout=.1, batch_first=True)
        self.gate = nn.Linear(256, 1); self.fuse = nn.Sequential(nn.Linear(DIM + 256, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(.4), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(.3)); self.cls = nn.Linear(256, 2); self.tcl_cls = nn.Linear(256, 2)
    def video(self, h):
        for l in self.blocks:
            h = layer_out(l(h))
        return (self.norm(h) if self.norm is not None else h).reshape(h.size(0), NSEG, -1, DIM).mean(2)
    def head(self, v, g32, s12):
        e = self.enc(g32); a, w = self.attention(v, self.seg(s12), v); x = v.mean(1) + a.mean(1) * (1 + torch.sigmoid(self.gate(e))); t = self.tcl_cls(e)
        return self.cls(self.fuse(torch.cat([x, e], 1))) + t, t, w.mean(1)

def descriptors(arm, d, y, tr):
    """Scaling and thresholds come from the training clips of this run only."""
    n = len(y); Mg = d["Mg"]
    if arm == "none":
        return np.zeros((n, 32), np.float32), np.zeros((n, 8, 12), np.float32)
    A, B = (d["d16_motion"], d["d6_motion"]); z16, z6 = np.zeros_like(A), np.zeros_like(B)
    if arm == "orig":
        A, B = d["d16_orig"], d["d6_orig"]
    if arm == "contact":
        v = d["speed"]; pos = v[tr][v[tr] > 0]; sat = float(np.quantile(pos, .95)) if len(pos) else 1.0; Ml = np.clip(v / sat, 0, 1); tm = youden(Ml[tr].ravel(), np.repeat(y[tr], 16)); z16, z6 = tcl16(d["pkpt"], Ml, TAU_CONTACT, tm), seg6(d["pkpt"], Ml, TAU_CONTACT, tm)
    G, S = np.c_[A, z16], np.concatenate([B, z6], 2); std = lambda X, ax: (X - X[tr].mean(ax, keepdims=True)[0]) / (X[tr].std(ax, keepdims=True)[0] + 1e-3)
    return np.clip(std(G, 0), -5, 5).astype(np.float32), np.clip(std(S, (0, 1)), -5, 5).astype(np.float32)

def folds(d, y, r):
    al = np.setdiff1d(np.r_[d["train"], d["val"], d["test"]], d["dropped"]); return al, [al[b] for _, b in StratifiedGroupKFold(FOLDS2 if not SMOKE else 2, shuffle=True, random_state=100 + r).split(al, y[al], d["group"][al])]

def main():
    kind, arm = sys.argv[1], sys.argv[2]; d = dict(np.load(D("features", "descriptors.npz"))); y = np.load(D("features", "clips.npz"))["label"]; vid = np.load(D("features", "video_index.npy")); tok = TokenFile(os.path.join(CACHE, "tokens_block9.npy")); start()
    if kind == "cv":
        r, f = int(sys.argv[3]), int(sys.argv[4]); seed = 1000 + 10 * r + f; al, fo = folds(d, y, r); te = fo[f]; tr = np.setdiff1d(al, te); name = f"cv_{arm}_rep{r}_fold{f}"
    else:
        seed = int(sys.argv[3]); te = d["test"]; tr = np.r_[d["train"], d["val"]]; name = f"official_{arm}_seed{seed}"
    out = D("runs2", name)
    if os.path.exists(os.path.join(out, "metrics.json")):
        return
    os.makedirs(out, exist_ok=True); G, S = descriptors(arm, d, y, tr); G, S, Y = torch.from_numpy(G), torch.from_numpy(S), torch.from_numpy(y.astype(np.int64)); t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = dict(device_type=dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16); bb = load_backbone(); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); m = Net(bb).to(dev); del bb
    old = list(m.blocks.parameters()) + (list(m.norm.parameters()) if m.norm is not None else []); ids = {id(p) for p in old}; opt = torch.optim.AdamW([dict(params=old, lr=LR), dict(params=[p for p in m.parameters() if id(p) not in ids], lr=LR_NEW)], weight_decay=WD)
    ep_n = EPOCHS2 if not SMOKE else 2; nb = int(np.ceil(len(tr) / BATCH)); tot = ep_n * nb; sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / nb, .5 * (1 + np.cos(np.pi * min(1, max(0, s - nb) / max(1, tot - nb)))))); crit = nn.CrossEntropyLoss(weight=torch.tensor(CLASS_W, device=dev), label_smoothing=SMOOTH); sc = torch.amp.GradScaler(dev, enabled=dev == "cuda"); order = np.random.default_rng(seed); hist = []
    for ep in range(ep_n):
        m.train(); L = ok = 0
        for step, (j, t) in enumerate(batches(tok, vid, order.permutation(tr), BATCH)):
            if dev == "cuda":
                time.sleep(.008)                    # leaves the card free for the screen
                if step % 100 == 99:
                    torch.cuda.empty_cache()
            yy = Y[j].to(dev)
            with torch.autocast(**amp):
                o, a, _ = m.head(m.video(t.to(dev, non_blocking=True).float()), G[j].to(dev), S[j].to(dev)); loss = crit(o, yy) + AUX * crit(a, yy)
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(m.parameters(), CLIP); sc.step(opt); sc.update(); sch.step(); L += float(loss.detach()) * len(j); ok += int((o.argmax(1) == yy).sum())
        hist.append(dict(epoch=ep + 1, loss=L / len(tr), train_acc=ok / len(tr)))
        clear(); note(name, f"epoch {ep + 1}"); wait_for_ram()
        if dev == "cuda":
            cool_down()
        if stop_requested():
            raise SystemExit(3)
    opt.zero_grad(set_to_none=True); clear(); m.eval(); V = []
    with torch.no_grad():
        for j, t in batches(tok, vid, te, 8):
            with torch.autocast(**amp):
                V.append(m.video(t.to(dev).float()).float())
        V = torch.cat(V); run = lambda q: [x.float().cpu().numpy() for x in m.head(V, G[q].to(dev), S[q].to(dev))]; o, a, w = run(te); sh = [run(te[np.random.default_rng(s).permutation(len(te))])[0] for s in range(10)]
    pr = lambda x: 1 / (1 + np.exp(x[:, 0] - x[:, 1])); np.savez_compressed(os.path.join(out, "predictions.npz"), idx=te, prob=pr(o), tcl_prob=pr(a), attn=w.astype(np.float16), prob_shuffled=np.stack([pr(x) for x in sh]))
    jdump(dict(name=name, kind=kind, arm=arm, seed=seed, repeat=int(sys.argv[3]) if kind == "cv" else None, fold=int(sys.argv[4]) if kind == "cv" else None, n_train=len(tr), n_test=len(te), decisions_changed_when_shuffled=float(np.mean([(x.argmax(1) != o.argmax(1)).mean() for x in sh])), seconds=time.time() - t0, history=hist), os.path.join(out, "metrics.json"))
    log(f"{name}: finished in {(time.time()-t0)/60:.1f} min")        # test scores are not printed on purpose

if __name__ == "__main__":
    main()
