"""Keeps the computer usable during round 2: small video memory, small RAM, short pauses. Nothing here changes a training result."""
from common import *
import gc, threading, queue, torch
MEM = D("logs", "memory_log.csv")

class TokenFile:
    """Reads one clip at a time with ordinary file reads. The 5.5 GB file is not mapped into this process's memory."""
    def __init__(self, p):
        m = np.load(p, mmap_mode="r"); self.shape, self.dtype, self.off = m.shape[1:], m.dtype, m.offset; del m
        self.size = int(np.prod(self.shape)) * self.dtype.itemsize; self.f = open(p, "rb", buffering=0); self.lock = threading.Lock()
    def __getitem__(self, i):
        a = np.empty(self.shape, self.dtype); v = memoryview(a).cast("B"); n = 0
        with self.lock:
            self.f.seek(self.off + int(i) * self.size)
            while n < self.size:
                k = self.f.readinto(v[n:])
                if not k:
                    raise IOError("token file ended early")
                n += k
        return a

def batches(tok, vid, idx, bs):
    """Same clips in the same order as before, with at most 2 batches waiting and no locked (pinned) memory."""
    q = queue.Queue(2)
    def run():
        try:
            for s in range(0, len(idx), bs):
                j = idx[s:s + bs]; q.put((j, torch.from_numpy(np.stack([tok[vid[i]] for i in j]))))
            q.put(None)
        except Exception as e:
            q.put(e)
    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not None:
        if isinstance(x, Exception):
            raise x
        yield x

def ram():
    """(free, total) RAM in GB."""
    if os.name != "nt":
        return float("nan"), float("nan")
    class S(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]
    try:
        s = S(); s.n = ctypes.sizeof(S); ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)); return (s.ap / 1e9, s.tp / 1e9) if ok else (float("nan"), float("nan"))
    except Exception:
        return float("nan"), float("nan")

def start():
    """Lower priority than the user's programs, and never more than 70% of the card."""
    try:
        if os.name == "nt":
            k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)
    except Exception as e:
        log("priority not lowered:", e)
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.70); torch.cuda.empty_cache()

def clear():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def note(name, where):
    try:
        _note(name, where)
    except Exception as e:
        log("memory line not written:", e)

def _note(name, where):
    """One line per epoch, forced to disk, so that a freeze leaves a trace."""
    c = torch.cuda.is_available(); g = gpu_state() or [float("nan")] * 4; r = ram(); new = not os.path.exists(MEM)
    with open(MEM, "a", encoding="utf-8") as f:
        if new:
            f.write("time,run,where,run_vram_now_gb,run_vram_peak_gb,card_used_gb,card_total_gb,gpu_c,ram_free_gb,ram_total_gb\n")
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{name},{where},{torch.cuda.memory_reserved()/1e9 if c else 0:.2f},{torch.cuda.max_memory_reserved()/1e9 if c else 0:.2f},{g[1]/1024:.2f},{g[2]/1024:.2f},{g[0]:.0f},{r[0]:.1f},{r[1]:.1f}\n"); f.flush(); os.fsync(f.fileno())

def wait_for_ram(least=1.5, longest=180):
    t = time.time()
    while ram()[0] < least and time.time() - t < longest:
        clear(); time.sleep(10)
