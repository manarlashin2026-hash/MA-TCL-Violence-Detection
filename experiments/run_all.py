"""Runs everything in order. Safe to close and start again: finished work is skipped."""
from common import *
PY = sys.executable; HERE = os.path.dirname(os.path.abspath(__file__)); STATUS = D("logs", "STATUS.txt"); FULL = D("logs", "full_log.txt"); DONE = D("logs", "ALL_TRAINING_DONE.txt")

def status(t):
    g = gpu_state()
    with open(STATUS, "w", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + t + "\n" + (f"GPU {g[0]:.0f} C, {g[1]/1024:.1f}/{g[2]/1024:.1f} GB used\n" if g else "") + f"Free disk {free_gb():.0f} GB\n")

def run(*a):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1"); p = subprocess.Popen([PY, os.path.join(HERE, a[0]), *map(str, a[1:])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env, cwd=ROOT)
    with open(FULL, "a", encoding="utf-8") as f:
        for l in p.stdout:
            print(l, end="", flush=True); f.write(l); f.flush()
    return p.wait()

def must(name, *a):
    status("Running: " + name); log("==", name); c = run(*a)
    if stop_requested():
        status("Stopped by STOP.txt"); raise SystemExit("Stopped by STOP.txt. Start RUN_ALL.bat again to continue.")
    if c:
        status(f"PROBLEM in: {name} (see logs/full_log.txt)"); raise SystemExit(f"Problem in: {name}. Details are in logs/full_log.txt")

def clear_temporary(final=False):
    """Removes only files that these scripts created in cache/ and that can be computed again."""
    names = [f for f in glob.glob(os.path.join(CACHE, "s1_parts", "*.npz")) if os.path.exists(D("features", "clips.npz"))]
    if final:
        names += [os.path.join(CACHE, "tokens_block9.npy"), os.path.join(CACHE, "tokens_done.npy")] + glob.glob(os.path.join(CACHE, "short_names", "*.avi"))
    for f in names:
        if os.path.exists(f):
            os.remove(f)

def main():
    keep_awake(True)
    if os.name == "nt":                             # a click inside the window must not freeze the run
        k = ctypes.windll.kernel32; h = k.GetStdHandle(-10); m = ctypes.c_uint32()
        if k.GetConsoleMode(h, ctypes.byref(m)):
            k.SetConsoleMode(h, (m.value & ~0x40) | 0x80)
    if os.path.exists(D("STOP.txt")):
        os.remove(D("STOP.txt"))
    must("0/7 computer check", "s0_check.py")
    if not os.path.exists(DONE):
        must("1/7 finding and identifying the clips", "s1_index.py"); clear_temporary()
        must("2/7 video features", "s2_features.py"); must("3/7 contact scores and screening", "s3_contact.py"); must("blind frame check", "s8_label_frames.py")
        jobs = [("rwf", a, s) for s in SEEDS for a in ARMS] + [("sc", a, r, f) for r in range(SC_REPEATS) for f in range(SC_FOLDS) for a in SC_ARMS]
        if SMOKE:
            jobs = [("rwf", a, s) for s in SEEDS[:2] for a in ARMS] + [("sc", a, 0, 0) for a in SC_ARMS]
        name = lambda j: f"rwf_{j[1]}_seed{j[2]}" if j[0] == "rwf" else f"sc_{j[1]}_rep{j[2]}_fold{j[3]}"; left = [j for j in jobs if not os.path.exists(os.path.join(RUNS, name(j), "metrics.json"))]
        w = lambda j: 1.0 if j[0] == "rwf" else 0.18; spent = units = 0.0; bad = 0; failed = []
        for i, j in enumerate(left):
            eta = f", about {spent/units*sum(map(w, left[i:]))/3600:.1f} h left" if units else ""
            status(f"4/7 training: {len(jobs)-len(left)+i} of {len(jobs)} runs finished{eta}\nNow: {name(j)}"); log(f"-- run {len(jobs)-len(left)+i+1}/{len(jobs)}{eta}"); t = time.time(); c = run("s4_train.py", *j)
            if stop_requested():
                status("Stopped by STOP.txt"); raise SystemExit("Stopped by STOP.txt. Start RUN_ALL.bat again to continue.")
            if c:
                time.sleep(30); c = run("s4_train.py", *j)
            if c:
                failed.append(name(j)); bad += 1; log("!! failed twice:", name(j))
                if bad >= 3:
                    status("PROBLEM: 3 runs in a row failed (see logs/full_log.txt)"); raise SystemExit("Three runs in a row failed, stopping.")
                continue
            bad = 0; spent += time.time() - t; units += w(j)
        if failed:
            status(f"PROBLEM: {len(failed)} runs failed: {failed}"); raise SystemExit("Some runs failed. Start RUN_ALL.bat again to retry them.")
        must("5/7 sensitivity", "s6_sensitivity.py"); must("6/7 cost", "s7_cost.py"); jdump(dict(finished=time.strftime("%Y-%m-%d %H:%M")), DONE)
    must("7/7 statistics", "s5_statistics.py"); clear_temporary(final=True)
    status("FINISHED. Results are in the results folder."); log("FINISHED")

if __name__ == "__main__":
    main()
