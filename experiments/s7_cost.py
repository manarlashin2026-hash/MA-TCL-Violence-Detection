"""Stage 7. Time per clip of every part, one clip at a time, as a deployed system would run it."""
from common import *
os.environ["HF_HUB_OFFLINE"] = "1"
import torch, cv2
from video import read_clip, orig_scores, short_flow, scale_to
from model import load_backbone, FrozenPart, MATCL

def main():
    out = os.path.join(RES, "07_cost.json")
    if os.path.exists(out):
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"; z = np.load(D("features", "clips.npz")); te = np.load(D("features", "descriptors.npz"))["test"]; b = load_backbone().to(dev).eval(); fz = FrozenPart(b); m = MATCL(b, "segment").to(dev).eval()
    from ultralytics import YOLO as Y
    yolo = Y(D("cache", YOLO)); T = {k: [] for k in ("decode", "tcl_paper", "short_flow", "people_detection", "network")}; sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    for n, i in enumerate(np.random.default_rng(0).permutation(te)[:35 if not SMOKE else 3]):
        a = time.perf_counter(); fr, ne, fps, _ = read_clip(str(z["video"][i])); b_ = time.perf_counter(); orig_scores([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in fr]); c = time.perf_counter(); short_flow(ne); d = time.perf_counter()
        for s in (0, 8):
            yolo.predict([scale_to(f, 640)[0] for f in fr[s:s + 8]], imgsz=640, half=dev == "cuda", device=0 if dev == "cuda" else "cpu", verbose=False)
        sync(); e = time.perf_counter(); x = torch.randn(1, 16, 3, 224, 224, device=dev)
        with torch.no_grad(), torch.autocast(dev, torch.float16 if dev == "cuda" else torch.bfloat16):
            m(fz(x), torch.zeros(1, 16, device=dev), torch.zeros(1, 8, 6, device=dev)).cpu()
        sync(); f = time.perf_counter()
        if n >= (5 if not SMOKE else 0):
            for k, v in zip(T, (b_ - a, c - b_, d - c, e - d, f - e)):
                T[k].append(1000 * v)
    jdump(dict(milliseconds_per_clip={k: dict(median=float(np.median(v)), p90=float(np.quantile(v, .9))) for k, v in T.items()}, clips=len(T["decode"]), gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", backbone_parameters_m=sum(p.numel() for p in b.parameters()) / 1e6), out); log("cost written")

if __name__ == "__main__":
    main()
