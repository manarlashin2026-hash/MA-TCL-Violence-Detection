"""Shared settings and helpers. Every choice that affects a result lives here."""
import os, sys, json, time, glob, subprocess, ctypes
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("EXP_ROOT") or os.path.join(REPO, "work")      # everything that a run writes goes here
DATA = os.environ.get("EXP_DATA") or os.path.join(REPO, "data")        # holds RWF-2000/ and SC-Fight-300/
D = lambda *p: os.path.join(ROOT, *p)
CACHE, FEAT, RUNS, RES, LOGS = D("cache"), D("features"), D("runs"), D("results"), D("logs")
for _d in (CACHE, FEAT, RUNS, RES, LOGS):
    os.makedirs(_d, exist_ok=True)

SMOKE = os.environ.get("EXP_SMOKE") == "1"          # tiny run used only to test the code
MODEL_CKPT = "MCG-NJU/videomae-base"
YOLO = os.environ.get("EXP_YOLO", "yolo11x-pose.pt")
NUM_FRAMES, NTOK, DIM, NSEG = 16, 1568, 768, 8
FROZEN = 9                                          # encoder blocks 1-9 frozen, 10-12 trained (as in the paper)

# ---- training recipe of Protocol A: unchanged from the first version ----
LR, WD, T0, ETA_MIN = 5e-5, 0.03, 12, 1e-7
CLASS_W, SMOOTH, CLIP = (1.5, 1.0), 0.2, 1.0
BATCH, MAX_EPOCHS, PATIENCE = 4, 40, 10
VAL_FRACTION, SPLIT_SEED = 0.15, 42
SEEDS = list(range(42, 52))                         # 10 seeds, fixed before any result was seen

# ---- TCL constants of the paper ----
TAU_P, TAU_M = 0.35, 0.15                           # TAU_P: threshold of the image-structure proxy
W_EDGE, W_TEX, W_ENT = 0.008, 0.4, 0.3
# ---- person-based contact (new) ----
DET_CONF = 0.25                                     # detector default, not tuned
KPT_CONF = 0.30
HEIGHT_RATIO = 0.5                                  # both people must be at a comparable depth
TAU_CONTACT = 0.6                                   # gap below 0.4 body heights = about one arm's length

ARMS = {  # name: (fusion, descriptor)
    "P-none":    ("pooled",  "none"),               # backbone only
    "P-orig":    ("pooled",  "orig"),               # model of the submitted paper
    "P-motion":  ("pooled",  "motion"),             # same descriptor with the proximity term removed
    "P-contact": ("pooled",  "contact"),            # person-based proximity
    "S-none":    ("segment", "none"),
    "S-motion":  ("segment", "motion"),
    "S-contact": ("segment", "contact"),            # proposed revision
}
SC_ARMS = ["P-none", "P-orig", "S-none", "S-motion", "S-contact"]
SC_REPEATS, SC_FOLDS = 2, 5

def log(*a):
    print(time.strftime("[%m-%d %H:%M:%S]"), *a, flush=True)

def jdump(o, p):
    t = p + ".tmp"
    with open(t, "w", encoding="utf-8") as f:
        json.dump(o, f, indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    os.replace(t, p)

def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)

def stop_requested():
    return os.path.exists(D("STOP.txt"))

def keep_awake(on=True):
    """Stops Windows from sleeping while this process lives; no setting is changed."""
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)

def gpu_state():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.total,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return [float(x) if x.strip().replace(".", "", 1).isdigit() else float("nan") for x in o.strip().splitlines()[0].split(",")]
    except Exception:
        return None

def cool_down(hot=83, cool=70, max_wait=900):
    """Pause when the card is hot, so an overnight run does not cook it."""
    s = gpu_state()
    if not s or not s[0] >= hot:
        return
    log(f"GPU at {s[0]:.0f} C, pausing until {cool} C")
    t = time.time()
    while time.time() - t < max_wait:
        time.sleep(15); s = gpu_state()
        if not s or s[0] <= cool:
            break

def free_gb(p=ROOT):
    import shutil
    return shutil.disk_usage(p).free / 1e9

def auc(score, y):
    from scipy.stats import rankdata
    y = np.asarray(y); r = rankdata(score); n1 = (y == 1).sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def tcl16(P, M, tp, tm):
    """The 16-value TCL descriptor of the paper, vectorised over clips. P, M: (clips, 16)."""
    P, M = np.asarray(P, np.float64), np.asarray(M, np.float64); n, T = P.shape
    hi = P > tp
    dur, ev = np.zeros(n), np.ones(n)
    for i in range(n):
        run = best = k = 0
        for v in hi[i]:
            if v:
                run += 1; best = max(best, run); k += run == 1
            else:
                run = 0
        dur[i] = best / T; ev[i] = 1.0 / max(1, k)
    cons = np.minimum(1, 1 / (P.std(1) + .1) / 10); mcons = np.minimum(1, 1 / (M.std(1) + .1) / 5)
    cnt = hi.sum(1); mc = np.where(cnt > 0, (M * hi).sum(1) / np.maximum(cnt, 1), 0)
    risk = (hi & (M > tm)).mean(1)
    bins = .5 * P.reshape(n, 8, 2).mean(2) + .5 * M.reshape(n, 8, 2).mean(2)
    return np.c_[dur, cons, P.mean(1), ev, mc, mcons, M.max(1), risk, bins].astype(np.float32)

def seg6(P, M, tp, tm):
    """Per-segment TCL tokens: (clips, 8 segments, 6 values); a segment is the 2 frames of one VideoMAE tubelet."""
    n = len(P); p, m = np.asarray(P).reshape(n, 8, 2), np.asarray(M).reshape(n, 8, 2)
    f = [p.mean(2), m.mean(2), m.max(2), (p > tp).mean(2), (m > tm).mean(2), ((p > tp) & (m > tm)).mean(2)]
    return np.stack(f, 2).astype(np.float32)

def proximity_orig(comp, we=W_EDGE, wv=W_TEX, wh=W_ENT):
    """comp: (..., 3) = edge density (Canny sum / area), texture sd / 255, normalised entropy."""
    return np.clip(comp[..., 0] * we + comp[..., 1] * wv + comp[..., 2] * wh, 0, 1)
