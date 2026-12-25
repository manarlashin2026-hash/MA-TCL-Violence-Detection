"""Stage 2 (GPU). One pass over all videos: frozen VideoMAE tokens, people (boxes + key points), short-interval flow."""
from common import *
import torch, cv2
from torch.utils.data import Dataset, DataLoader
from video import read_clip, short_flow, scale_to
from model import load_backbone, FrozenPart

class Clips(Dataset):
    def __init__(self, files, idx):
        from transformers import VideoMAEImageProcessor
        self.files, self.idx = files, idx
        self.proc = VideoMAEImageProcessor() if SMOKE else VideoMAEImageProcessor.from_pretrained(MODEL_CKPT)
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, j):
        i = int(self.idx[j]); frames, neigh, fps, _ = read_clip(str(self.files[i]))
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
        px = self.proc(rgb, return_tensors="pt")["pixel_values"][0]
        det = [scale_to(f, 640) for f in frames]
        return i, px.half(), np.stack([d[0] for d in det]), short_flow(neigh), fps

def main():
    z = np.load(os.path.join(FEAT, "clips.npz")); uniq, inv = np.unique(z["video"], return_inverse=True)
    n = len(uniq); dev = "cuda" if torch.cuda.is_available() else "cpu"
    pdir = os.path.join(CACHE, "people"); os.makedirs(pdir, exist_ok=True)
    tokp, donep = os.path.join(CACHE, "tokens_block9.npy"), os.path.join(CACHE, "tokens_done.npy")
    np.save(os.path.join(FEAT, "video_index.npy"), inv)
    done = np.load(donep) if os.path.exists(donep) and os.path.exists(tokp) else np.zeros(n, bool)
    if len(done) != n:
        done = np.zeros(n, bool)
    if not done.any():
        need = n * NTOK * DIM * 2 / 1e9
        if free_gb() < need + 8:
            raise SystemExit(f"Need {need+8:.0f} GB free on this disk, found {free_gb():.0f} GB.")
        np.lib.format.open_memmap(tokp, mode="w+", dtype=np.float16, shape=(n, NTOK, DIM)).flush()
    if done.all():
        log("stage 2 already done"); return
    tok = np.load(tokp, mmap_mode="r+")
    b = load_backbone().eval(); fz = FrozenPart(b).to(dev).eval()
    if not done.any():                              # proof that caching does not change the network
        from model import MATCL
        x = torch.randn(1, 16, 3, 224, 224, device=dev); b.to(dev)
        with torch.no_grad():
            full = b(x).last_hidden_state; m = MATCL(b, "pooled").to(dev).eval(); h = fz(x)
            for l in m.blocks:
                h = l(h)[0] if isinstance(l(h), tuple) else l(h)
            if m.norm is not None:
                h = m.norm(h)
            diff = float((full - h).abs().max())
        jdump(dict(max_abs_difference_split_vs_full_backbone=diff), os.path.join(RES, "02_cache_equivalence.json")); log(f"split backbone vs full backbone: max difference {diff:.2e}")
        assert diff < 1e-3
        del m
    from ultralytics import YOLO as Y
    yolo = Y(D("cache", YOLO))                       # downloaded there on first use
    todo = np.where(~done)[0]; nw = 0 if SMOKE else max(1, min(4, (os.cpu_count() or 4) - 2))
    dl = DataLoader(Clips(uniq, todo), batch_size=None, num_workers=nw, prefetch_factor=2 if nw else None)
    t0 = time.time()
    for c, (i, px, det, flow, fps) in enumerate(dl):
        det = det.numpy() if torch.is_tensor(det) else det; flow = flow.numpy() if torch.is_tensor(flow) else flow
        with torch.no_grad(), torch.autocast(dev, torch.float16 if dev == "cuda" else torch.bfloat16):
            tok[i] = fz(px[None].to(dev).float())[0].float().clamp(-6e4, 6e4).cpu().numpy().astype(np.float16)
        B, K, F_ = [], [], []
        for s in range(0, 16, 8):
            for t, r in enumerate(yolo.predict(list(det[s:s + 8]), imgsz=640, conf=DET_CONF, half=dev == "cuda", device=0 if dev == "cuda" else "cpu", verbose=False)):
                if r.boxes is not None and len(r.boxes):
                    bx = r.boxes; k = r.keypoints.data.cpu().numpy() if r.keypoints is not None else np.zeros((len(bx), 17, 3))
                    B.append(np.c_[bx.xyxy.cpu().numpy(), bx.conf.cpu().numpy()]); K.append(k); F_.append(np.full(len(bx), s + t))
        np.savez_compressed(os.path.join(pdir, f"{i:05d}.npz"), box=np.concatenate(B) if B else np.zeros((0, 5)), kpt=np.concatenate(K) if K else np.zeros((0, 17, 3)),
                            frame=np.concatenate(F_) if F_ else np.zeros(0, int), flow=flow, hw=np.array(det.shape[1:3]), fps=float(fps))
        done[i] = True
        if (c + 1) % 50 == 0:
            tok.flush(); np.save(donep, done); log(f"  {c+1}/{len(todo)} clips, {(time.time()-t0)/(c+1)*(len(todo)-c-1)/60:.0f} min left")
            if dev == "cuda":
                torch.cuda.empty_cache(); cool_down()
            if stop_requested():
                raise SystemExit("STOP.txt found: stopped cleanly.")
    tok.flush(); np.save(donep, done)

if __name__ == "__main__":
    main()
