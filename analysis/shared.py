"""Paths, stored data, and small functions used by every analysis script."""
import json, glob, os, sys
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "figures"); os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("EXP_ROOT", os.path.join(REPO, "work"))
sys.path.insert(0, os.path.join(REPO, "experiments"))
from common import tcl16, proximity_orig  # noqa: E402,F401

R = lambda *p: os.path.join(REPO, *p)
d = np.load(R("analysis_data", "descriptors.npz"))    # Pc: p_t, Mc: v_t, Mg: m_t, Po: image-structure proxy; (clips, 16 frames)
c = np.load(R("analysis_data", "clips.npz"))
y, g = c["label"], d["group"]                         # 1 = violent; source group of every clip
tr, held, sc = d["train"], np.r_[d["val"], d["test"]], d["sc"]
sc283 = sc[~np.isin(sc, d["sc_overlap"])]             # SC-Fight clips that do not also occur in RWF-2000
rwf = np.setdiff1d(np.r_[tr, held], d["dropped"])     # the 1,987 clips of Protocol B
TAU_P, TAU_V, TAU_M = .6, .0869, .15

PRED = {k: np.load(R("predictions", k + ".npz")) for k in ("runs", "runs2")}

class pred:
    """Stored output of one trained network, for example pred("runs", "rwf_S-contact_seed42")["test_prob"]."""
    def __init__(self, kind, name):
        self.z, self.name = PRED[kind], name
    def __getitem__(self, k):
        return self.z[f"{self.name}/{k}"]

def cv_probabilities(arm):
    """Protocol B: probability of violence for every clip, one row per repeat. Each clip is scored by a network that did not see it."""
    P = np.full((3, len(y)), np.nan)
    for r in range(3):
        for f in range(5):
            q = pred("runs2", f"cv_{arm}_rep{r}_fold{f}"); assert np.isnan(P[r, q["idx"]]).all(); P[r, q["idx"]] = q["prob"]
    return P

def sc_probabilities(arm="P-none"):
    P = np.full((2, len(y)), np.nan)
    for r in range(2):
        for f in range(5):
            q = pred("runs", f"sc_{arm}_rep{r}_fold{f}"); P[r, q["test_idx"]] = q["test_prob"]
    return P

def auc(s, e, w=None):
    """Area under the ROC curve with clip weights; ties count one half."""
    e = np.asarray(e, bool); w = np.ones(len(e)) if w is None else w
    u, i = np.unique(s, return_inverse=True); a = np.bincount(i, w * e, len(u)); b = np.bincount(i, w * ~e, len(u)); q = np.cumsum(b) - b
    return float((a * (q + .5 * b)).sum() / (a.sum() * b.sum()))

def boot(ids, n, seed):
    """Bootstrap weights that resample source groups, not clips."""
    ut, ti = np.unique(g[ids], return_inverse=True); r = np.random.default_rng(seed)
    return [np.bincount(r.integers(0, len(ut), len(ut)), minlength=len(ut))[ti].astype(float) for _ in range(n)]

def ci(v, level=.95):
    return np.nanquantile(v, [(1 - level) / 2, (1 + level) / 2], axis=0)

def longest_run(m):
    o = np.zeros(len(m), int); r = np.zeros(len(m), int)
    for t in range(m.shape[1]):
        r = np.where(m[:, t], r + 1, 0); o = np.maximum(o, r)
    return o

def logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))

def style():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.font_manager as fm
    names = {f.name for f in fm.fontManager.ttflist}
    plt.rcParams.update({"font.family": next((n for n in ("Liberation Sans", "Arial", "DejaVu Sans") if n in names), "sans-serif"), "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "mathtext.fontset": "stixsans", "savefig.bbox": "tight", "savefig.dpi": 300})
    return plt
C1, C2, C3 = "#1F5A93", "#B5480F", "#6B6B6B"
