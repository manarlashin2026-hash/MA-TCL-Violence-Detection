"""Stage 4 (GPU). One training run = one process, so video memory is fully released between runs.
usage: s4_train.py rwf <arm> <seed>   |   s4_train.py sc <arm> <repeat> <fold>
The test clips are read once, after training has ended and the epoch has been chosen on the validation clips."""
from common import *
os.environ["HF_HUB_OFFLINE"] = "1"
import random, queue, threading, torch, torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from model import load_backbone, MATCL

def batches(tok, vid, idx, bs):
    """Reads ahead in a thread; the tokens stay on disk and Windows caches what fits in RAM."""
    q = queue.Queue(6)
    def run():
        for s in range(0, len(idx), bs):
            j = idx[s:s + bs]; t = torch.from_numpy(np.stack([tok[vid[i]] for i in j]))
            q.put((j, t.pin_memory() if torch.cuda.is_available() else t))
        q.put(None)
    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not None:
        yield x

def main():
    kind, arm = sys.argv[1], sys.argv[2]; fusion, desc = ARMS[arm]
    d = np.load(D("features", "descriptors.npz")); y = np.load(D("features", "clips.npz"))["label"]; vid = np.load(D("features", "video_index.npy"))
    tok = np.load(os.path.join(CACHE, "tokens_block9.npy"), mmap_mode="r")
    if kind == "rwf":
        seed = int(sys.argv[3]); tr, va = d["train"], d["val"]; evals = {"test": d["test"], "sc": d["sc"]}; name = f"rwf_{arm}_seed{seed}"
    else:
        r, f = int(sys.argv[3]), int(sys.argv[4]); seed = 42 + 10 * r + f; te = d[f"scfold_{r}_{f}"]; rest = np.setdiff1d(d["sc"], te)
        a, b = next(StratifiedGroupKFold(6 if not SMOKE else 2, shuffle=True, random_state=seed).split(rest, y[rest], d["group"][rest])); tr, va = rest[a], rest[b]; evals = {"test": te}; name = f"sc_{arm}_rep{r}_fold{f}"
    out = os.path.join(RUNS, name)
    if os.path.exists(os.path.join(out, "metrics.json")):
        return
    os.makedirs(out, exist_ok=True)
    z16 = np.zeros((len(y), 16), np.float32) if desc == "none" else d[f"d16_{desc}"]; z6 = np.zeros((len(y), 8, 6), np.float32) if desc == "none" else d[f"d6_{desc}"]
    z16, z6 = torch.from_numpy(z16), torch.from_numpy(z6); Y = torch.from_numpy(y.astype(np.int64))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = dict(device_type=dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16)
    bb = load_backbone(); torch.manual_seed(seed); model = MATCL(bb, fusion).to(dev); del bb
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD); sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=T0, eta_min=ETA_MIN)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(CLASS_W, device=dev), label_smoothing=SMOOTH); scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    order = np.random.default_rng(seed)             # same clip order for every arm with the same seed

    @torch.no_grad()
    def predict(idx):
        model.eval(); lo, ga, at = [], [], []
        for j, t in batches(tok, vid, idx, 8):
            with torch.autocast(**amp):
                o, w, g = model.head(model.video(t.to(dev, non_blocking=True).float()), z16[j].to(dev), z6[j].to(dev), need_attn=True)
            lo.append(o.float().cpu()); ga.append(g.float().cpu()); at.append(w.float().mean(1).cpu())
        return torch.cat(lo), torch.cat(ga).numpy()[:, 0], torch.cat(at).numpy()

    hist, best, wait, state = [], (-1.0, -1e9), 0, None; epochs = 2 if SMOKE else MAX_EPOCHS; nb = int(np.ceil(len(tr) / BATCH))
    for ep in range(epochs):
        t0 = time.time(); model.train(); tot = ok = 0
        for i, (j, t) in enumerate(batches(tok, vid, order.permutation(tr), BATCH)):
            yy = Y[j].to(dev)
            with torch.autocast(**amp):
                o = model(t.to(dev, non_blocking=True).float(), z16[j].to(dev), z6[j].to(dev)); loss = crit(o, yy)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), CLIP); scaler.step(opt); scaler.update(); sch.step(ep + i / nb)
            tot += loss.item() * len(j); ok += (o.argmax(1) == yy).sum().item()
        lv = predict(va)[0]; f1 = f1_score(y[va], lv.argmax(1), average="macro"); vl = float(crit(lv.to(dev), Y[va].to(dev)))
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(tr), train_acc=ok / len(tr), val_f1=float(f1), val_acc=float((lv.argmax(1).numpy() == y[va]).mean()), val_loss=vl, seconds=time.time() - t0))
        improved = f1 > best[0] + 1e-9
        if (f1, -vl) > best:                        # ties in F1 are settled by the lower validation loss
            best = (f1, -vl); best_ep = ep + 1; state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        wait = 0 if improved else wait + 1
        if dev == "cuda":
            cool_down()
        if stop_requested():
            raise SystemExit(3)
        if wait >= PATIENCE:
            break
    soft = lambda l: torch.softmax(l, 1)[:, 1].numpy(); P = {}
    last = predict(evals["test"])[0]; P["test_prob_last_epoch"] = soft(last)
    model.load_state_dict(state); lv, gv, _ = predict(va); P.update(val_idx=va, val_prob=soft(lv))
    for k, idx in evals.items():
        l, g, w = predict(idx); P.update({f"{k}_idx": idx, f"{k}_prob": soft(l), f"{k}_gate": g, f"{k}_attn": w.astype(np.float16)})
    np.savez_compressed(os.path.join(out, "predictions.npz"), **P)
    if kind == "rwf" and (seed < SEEDS[0] + 3 or free_gb() > 25):
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in state.items()}, os.path.join(out, "weights_fp16.pt"))
    pr = P["test_prob"] > .5; ye = y[evals["test"]]
    m = dict(name=name, dataset=kind, arm=arm, fusion=fusion, descriptor=desc, seed=seed, n_train=len(tr), n_val=len(va), best_epoch=best_ep, epochs_run=len(hist), val_f1=best[0],
             trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad), peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else None, seconds=sum(h["seconds"] for h in hist), history=hist)
    if kind == "sc":
        m.update(repeat=int(sys.argv[3]), fold=int(sys.argv[4]))
    jdump(m, os.path.join(out, "metrics.json"))
    log(f"{name}: best epoch {best_ep}/{len(hist)}, val F1 {best[0]:.3f}, {m['seconds']/60:.1f} min")      # test scores are not printed on purpose

if __name__ == "__main__":
    main()
