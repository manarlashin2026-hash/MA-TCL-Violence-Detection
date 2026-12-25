"""Round 2, part A. Did the models trained for the submitted paper (October 2026) use TCL?
The original checkpoints are loaded unchanged and the 400 official test clips are classified three ways:
with their own descriptor, with descriptors shuffled between clips, and with the descriptor set to zero."""
from common import *
import torch
from model import load_backbone, MATCL

def main():
    out = D("results2", "A_original_models.json")
    if os.path.exists(out):
        return
    os.makedirs(D("results2"), exist_ok=True); base = os.environ.get("EXP_FIRST_VERSION") or D("first_version_checkpoints"); dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(D("features", "descriptors.npz")); y = np.load(D("features", "clips.npz"))["label"]; vid = np.load(D("features", "video_index.npy")); te = d["test"]; yt = y[te]; tok = np.load(os.path.join(CACHE, "tokens_block9.npy"), mmap_mode="r"); X = d["d16_orig"][te]; Z6 = torch.zeros(1, 8, 6)
    pub = {"MA-TCL, best epoch": ("rwf2000_official_split_results", "best_rwf2000_model.pth"), "MA-TCL, last epoch (reported in the paper)": ("rwf2000_official_split_results", "last_checkpoint.pth"), "no-TCL control, last epoch (reported in the paper)": ("rwf2000_official_split_results_noTCL", "last_checkpoint.pth")}; rep = {}
    ref = load_backbone().state_dict()
    for name, (a, b) in pub.items():
        p = os.path.join(base, a, b)
        if not os.path.exists(p):
            rep[name] = "file not found"; continue
        ck = torch.load(p, map_location="cpu", weights_only=False); sd = ck["model_state"]; new = {}      # the authors' own files
        for k, v in sd.items():
            if k.startswith("backbone.encoder.layer.") and int(k.split(".")[3]) >= FROZEN:
                q = k.split("."); new["blocks." + str(int(q[3]) - FROZEN) + "." + ".".join(q[4:])] = v
            elif k.startswith("backbone.layernorm."):
                new["norm." + k.split(".")[-1]] = v
            elif k.startswith("tcl_fusion."):
                new[k[11:].replace("fusion.", "fuse.", 1) if k.startswith("tcl_fusion.fusion.") else k[11:]] = v
            elif k.startswith("classifier."):
                new[k] = v
        frozen = max([float((sd["backbone." + k] - v).abs().max()) for k, v in ref.items() if "backbone." + k in sd and (k.startswith("embeddings") or (k.startswith("encoder.layer.") and int(k.split(".")[2]) < FROZEN))] or [float("nan")])
        m = MATCL(load_backbone(), "pooled"); miss, extra = m.load_state_dict(new, strict=False); m = m.to(dev).eval()
        bad = [k for k in miss if not k.startswith(("w_p.", "seg_encoder."))]
        if bad or extra:
            rep[name] = dict(error="weights do not fit", missing=bad[:5], unexpected=list(extra)[:5]); continue
        with torch.no_grad():
            S = torch.cat([m.video(torch.from_numpy(np.stack([tok[vid[i]] for i in te[s:s + 4]])).to(dev).float()) for s in range(0, len(te), 4)])
            def run(x):
                o, _, g = m.head(S, torch.from_numpy(x).to(dev), Z6.expand(len(x), -1, -1).to(dev), need_attn=True); return o.cpu().numpy(), g.cpu().numpy()[:, 0]
            none = name.startswith("no-TCL"); own = np.zeros_like(X) if none else X; o, g = run(own); h = o.argmax(1); mar = o[:, 1] - o[:, 0]; ch, fp, mv = [], [], []
            for s in range(50):
                q = run(X[np.random.default_rng(s).permutation(len(X))])[0]; ch.append(int((q.argmax(1) != h).sum())); fp.append(int(((q.argmax(1) == 1) & (yt == 0)).sum())); mv.append(float(np.abs(q[:, 1] - q[:, 0] - mar).mean()))
            z = run(np.zeros_like(X))[0]
        rep[name] = dict(epoch=int(ck["epoch"]) + 1, largest_change_in_frozen_weights=frozen, accuracy=float((h == yt).mean()), FP=int(((h == 1) & (yt == 0)).sum()), FN=int(((h == 0) & (yt == 1)).sum()), risk_gate_min=float(g.min()), risk_gate_max=float(g.max()),
                         margin_sd_between_clips=float(mar.std()), mean_margin_shift_when_shuffled=float(np.mean(mv)), decisions_changed_when_shuffled=dict(mean=float(np.mean(ch)), max=int(max(ch))), FP_when_shuffled=dict(mean=float(np.mean(fp)), min=int(min(fp)), max=int(max(fp))),
                         decisions_changed_when_zeroed=int((z.argmax(1) != h).sum()), FP_when_zeroed=int(((z.argmax(1) == 1) & (yt == 0)).sum()))
        log(name, json.dumps(rep[name])[:420]); del m, S, ck, sd
    jdump(rep, out)

if __name__ == "__main__":
    main()
