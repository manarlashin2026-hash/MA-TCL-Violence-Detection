"""Runs round 2. Safe to close and start again."""
from common import *
import shutil, threading, run_all as A
from s1_index import long_path
from r2_train import ARMS2, REPEATS2, FOLDS2, SEEDS2

def restore_short_copies():
    """Round 1 deleted its short-named copies of clips with very long names when it finished; make them again."""
    need = {os.path.basename(str(p))[:-4]: str(p) for p in np.load(D("features", "clips.npz"))["video"] if not os.path.exists(str(p))}
    for folder in ("RWF-2000", "RWF-2000-FULL", "RWF-2000-Subset-1000", "RWF-2000-Subset-300"):
        for p in (glob.glob(os.path.join(DATA, folder, "**", "*.avi"), recursive=True) if need else []):
            st = os.stat(long_path(p)); k = f"{st.st_size}_{int(st.st_mtime)}"
            if k in need:
                os.makedirs(os.path.dirname(need[k]), exist_ok=True); shutil.copyfile(long_path(p), need.pop(k))
    if need:
        raise SystemExit(f"{len(need)} clips were not found: {list(need.values())[:3]}")

def only_one():
    """Refuses to start twice. The lock disappears by itself when this window closes."""
    f = open(D("logs", "round2.lock"), "a+")
    if os.name == "nt":
        import msvcrt
        try:
            f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Round 2 is already running in another window.")
    return f

def train(j, minutes=30):
    """One run in its own process, which returns all its memory at the end. A run that hangs is ended and tried again."""
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1"); p = subprocess.Popen([A.PY, os.path.join(A.HERE, "r2_train.py"), *map(str, j)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env, cwd=ROOT)
    def late():
        log(f"no end after {minutes} minutes, ending this run"); p.kill()
    w = threading.Timer(minutes * 60, late); w.daemon = True; w.start()
    with open(A.FULL, "a", encoding="utf-8") as f:
        for l in p.stdout:
            print(l, end="", flush=True); f.write(l); f.flush()
    c = p.wait(); w.cancel(); time.sleep(10 if not SMOKE else 0); return c

def main():
    lock = only_one()  # noqa: F841  (kept open until the end)
    keep_awake(True); os.makedirs(D("results2"), exist_ok=True)
    if os.path.exists(D("STOP.txt")):
        os.remove(D("STOP.txt"))
    if os.name == "nt":
        k = ctypes.windll.kernel32; h = k.GetStdHandle(-10); m = ctypes.c_uint32()
        if k.GetConsoleMode(h, ctypes.byref(m)):
            k.SetConsoleMode(h, (m.value & ~0x40) | 0x80)
    jobs = [j for i in range(max(REPEATS2, len(SEEDS2))) for j in ([("cv", a, i, f) for f in range(FOLDS2) for a in ARMS2] if i < REPEATS2 else []) + [("official", a, SEEDS2[i]) for a in ARMS2]]
    if SMOKE:
        jobs = [("cv", a, 0, f) for f in range(2) for a in ARMS2] + [("official", a, s) for s in SEEDS2[:2] for a in ARMS2]
    name = lambda j: f"cv_{j[1]}_rep{j[2]}_fold{j[3]}" if j[0] == "cv" else f"official_{j[1]}_seed{j[2]}"; left = [j for j in jobs if not os.path.exists(D("runs2", name(j), "metrics.json"))]
    if left or not os.path.exists(D("results2", "A_original_models.json")):
        restore_short_copies(); A.must("round 2: video features (about 15 minutes)", "s2_features.py"); A.must("round 2: checking the original models", "r2_check_original.py"); spent = 0.0; bad = 0
        for i, j in enumerate(left):
            eta = f", about {spent/i*(len(left)-i)/3600:.1f} h left" if i else ""; A.status(f"Round 2 training: {len(jobs)-len(left)+i} of {len(jobs)} runs finished{eta}\nNow: {name(j)}"); log(f"-- round 2, run {len(jobs)-len(left)+i+1}/{len(jobs)}{eta}"); t = time.time(); c = train(j)
            if stop_requested():
                A.status("Stopped by STOP.txt"); raise SystemExit("Stopped by STOP.txt. Start RUN_ROUND2.bat again to continue.")
            if c:
                time.sleep(20); c = train(j); bad = bad + 1 if c else 0
                if bad >= 3:
                    A.status("PROBLEM: 3 runs in a row failed (see logs/full_log.txt)"); raise SystemExit("Three runs in a row failed, stopping.")
            spent += time.time() - t
        if any(not os.path.exists(D("runs2", name(j), "metrics.json")) for j in jobs):
            A.status("PROBLEM: some runs failed"); raise SystemExit("Some runs failed. Start RUN_ROUND2.bat again to retry them.")
    A.must("round 2: statistics", "r2_statistics.py"); A.clear_temporary(final=True); A.status("ROUND 2 FINISHED. Results are in the results2 folder."); log("ROUND 2 FINISHED")

if __name__ == "__main__":
    main()
