"""Stage 0. Looks at the computer and times the real training step before anything long starts."""
from common import *
import platform, torch, torchvision, transformers, sklearn, scipy, cv2, ultralytics

def main():
    ok = torch.cuda.is_available(); r = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__, ultralytics=ultralytics.__version__, opencv=cv2.__version__, sklearn=sklearn.__version__, cuda=ok, cpu_cores=os.cpu_count(), free_disk_gb=round(free_gb(), 1), data_folder_found=os.path.isdir(DATA))
    if ok:
        from model import MATCL, load_backbone
        r["gpu"] = torch.cuda.get_device_name(0); r["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1); m = MATCL(load_backbone(), "segment").cuda(); opt = torch.optim.AdamW(m.parameters(), lr=1e-5); sc = torch.amp.GradScaler("cuda")
        for i in range(25):
            if i == 5:
                torch.cuda.synchronize(); t = time.time()
            with torch.autocast("cuda", torch.float16):
                l = m(torch.randn(BATCH, NTOK, DIM, device="cuda"), torch.rand(BATCH, 16, device="cuda"), torch.rand(BATCH, 8, 6, device="cuda")).square().mean()
            sc.scale(l).backward(); sc.step(opt); sc.update(); opt.zero_grad()
        torch.cuda.synchronize(); r["seconds_per_training_step"] = round((time.time() - t) / 20, 4); r["peak_vram_gb_training"] = round(torch.cuda.max_memory_allocated() / 1e9, 2); r["estimated_minutes_per_epoch_without_disk"] = round(r["seconds_per_training_step"] * 340 / 60, 2)
    jdump(r, os.path.join(RES, "00_computer.json")); log(json.dumps(r))
    if not SMOKE and not ok:
        raise SystemExit("The graphics card is not visible to PyTorch. Nothing was started.")
    if not r["data_folder_found"]:
        raise SystemExit("Data folder not found: " + DATA)

if __name__ == "__main__":
    main()
