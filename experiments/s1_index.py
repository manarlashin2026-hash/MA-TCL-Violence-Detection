"""Stage 1. Find every RWF-2000 clip on this computer, identify it by its CONTENT, and rebuild the official split.

The main folder holds only part of the clips; the others are in the renamed copies (RWF-2000-FULL, Subset-*).
Each file's frame scores are compared with the per-clip scores published with the paper (reference/*.csv),
which name the official subset and the original file. Nothing in the data folder is changed."""
from common import *
from video import read_clip, orig_scores, thumb
import cv2, csv, re, shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

def long_path(p):
    """Windows refuses ordinary paths of 260 characters or more; this prefix lifts the limit."""
    return "\\\\?\\" + os.path.abspath(p) if os.name == "nt" else p

def short_copy(key, p):
    """Clips with very long or non-English names are read from a short-named copy in cache/, never renamed in place."""
    if len(os.path.abspath(p)) < 240 and p.isascii():
        return p
    q = os.path.join(CACHE, "short_names", key + ".avi"); os.makedirs(os.path.dirname(q), exist_ok=True)
    if not os.path.exists(q) or os.path.getsize(q) != os.path.getsize(long_path(p)):
        shutil.copyfile(long_path(p), q)
    return q

def work(a):
    key, path = a
    try:
        r = read_clip(path)
        if r is None:
            return key, path, None
        fr = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in r[0]]
        c, md, mf = orig_scores(fr)
        return key, path, dict(comp=c, md=md, mf=mf, fps=r[2], total=r[3], hw=np.array(fr[0].shape[:2]), thumb=thumb(fr))
    except Exception as e:
        return key, path, repr(e)

def main():
    out = os.path.join(FEAT, "clips.npz")
    if os.path.exists(out):
        log("stage 1 already done"); return
    part = os.path.join(CACHE, "s1_parts"); os.makedirs(part, exist_ok=True)
    files, seen = [], {}
    for folder in ("RWF-2000", "RWF-2000-FULL", "RWF-2000-Subset-1000", "RWF-2000-Subset-300"):
        for p in sorted(glob.glob(os.path.join(DATA, folder, "**", "*.avi"), recursive=True)):
            st = os.stat(long_path(p)); k = f"{st.st_size}_{int(st.st_mtime)}"
            if k not in seen:                       # same size and time stamp = same copy
                seen[k] = p; files.append((k, short_copy(k, p)))
    sc = [(f"sc_{os.path.basename(p)}", p) for sub in ("fight", "noFight")
          for p in sorted(glob.glob(os.path.join(DATA, "SC-Fight-300", sub, "*.mp4")))]
    log(f"{len(files)} distinct RWF files, {len(sc)} SC-Fight files, workers: {max(1, min(6, (os.cpu_count() or 4) - 2))}")
    todo = [f for f in files + sc if not os.path.exists(os.path.join(part, f[0] + ".npz"))]
    bad, t0 = [], time.time()
    with ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 4) - 2))) as ex:
        for i, fu in enumerate(as_completed([ex.submit(work, f) for f in todo])):
            k, p, r = fu.result()
            if isinstance(r, dict):
                np.savez(os.path.join(part, k + ".npz"), path=p, **r)
            else:
                bad.append((p, r))
            if (i + 1) % 100 == 0:
                log(f"  {i+1}/{len(todo)} files, {(time.time()-t0)/(i+1)*(len(todo)-i-1)/60:.0f} min left")
    load = {}
    for k, p in files + sc:
        f = os.path.join(part, k + ".npz")
        if os.path.exists(f):
            z = np.load(f, allow_pickle=False); load[k] = {q: z[q] for q in z.files}; load[k]["path"] = p
    rows = []
    def ref(name):
        with open(os.path.join(REPO, "reference", name), encoding="utf-8") as f:
            return [(r["path"], int(r["label"]), np.array(r["p_t"].split(), float), np.array(r["m_t"].split(), float)) for r in csv.DictReader(f)]
    fk = [k for k, _ in files if k in load]
    P = np.stack([proximity_orig(load[k]["comp"]) for k in fk]); M = np.stack([.4 * load[k]["md"] + .6 * load[k]["mf"] for k in fk])
    unmatched, worst = [], 0
    for path, lab, p, m in ref("tcl_features_rwf.csv"):
        d = np.maximum(np.abs(P - p).max(1), np.abs(M - m).max(1)); j = int(d.argmin())
        if d[j] < 1e-3:                             # true matches agree to about 1e-6; other clips differ by far more
            rows.append((path, lab, "rwf", fk[j], float(d[j]))); worst = max(worst, d[j])
        else:
            unmatched.append((path, float(d[j])))
    scdev = 0
    for path, lab, p, m in ref("tcl_features_scfight.csv"):
        k = "sc_" + os.path.basename(path)
        if k in load:
            q = load[k]; scdev = max(scdev, np.abs(proximity_orig(q["comp"]) - p).max()); rows.append((path, lab, "sc", k, 0.0))
        else:
            unmatched.append((path, None))
    path = np.array([r[0] for r in rows]); lab = np.array([r[1] for r in rows]); ds = np.array([r[2] for r in rows]); key = [r[3] for r in rows]
    np.savez_compressed(out, path=path, label=lab, dataset=ds, video=np.array([load[k]["path"] for k in key]), video_key=np.array(key),
        split=np.array([p.split("/")[2] if d == "rwf" else "sc" for p, d in zip(path, ds)]),
        source=np.array([re.sub(r"_\d+$", "", os.path.splitext(os.path.basename(p))[0]) if d == "rwf" else os.path.basename(p) for p, d in zip(path, ds)]),
        **{q: np.stack([load[k][q] for k in key]) for q in ("comp", "md", "mf", "hw", "thumb")},
        fps=np.array([float(load[k]["fps"]) for k in key]), total=np.array([int(load[k]["total"]) for k in key]))
    rep = dict(rwf_files_found=len(files), rwf_clips_identified=int((ds == "rwf").sum()), sc_clips=int((ds == "sc").sum()),
               largest_score_difference_rwf=float(worst), largest_proximity_difference_sc=float(scdev), unmatched=unmatched, unreadable=[str(b) for b in bad],
               per_split={f"{s}/{l}": int(((np.array([p.split('/')[2] for p in path]) == s) & (lab == l) & (ds == "rwf")).sum()) for s in ("train", "val") for l in (0, 1)})
    jdump(rep, os.path.join(RES, "01_dataset_identification.json")); log(json.dumps({k: v for k, v in rep.items() if k != "unmatched"}, ensure_ascii=False)[:900])
    n = rep["rwf_clips_identified"]
    if not SMOKE and n < 1980:
        os.remove(out)
        raise SystemExit(f"Only {n} of 1994 RWF-2000 clips were identified: stopping. See results/01_dataset_identification.json")

if __name__ == "__main__":
    main()
