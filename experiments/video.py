"""Decoding and per-clip measurements that run on the CPU."""
import cv2, numpy as np
cv2.setNumThreads(1)
NF = 16

def read_clip(path):
    """The 16 uniformly spaced frames used in the paper, plus each frame's direct neighbour (for real velocities)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if total <= 10:
        cap.release(); return None
    idx = np.linspace(0, total - 1, NF, dtype=int)
    frames, neigh = [], []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = cap.read()
        if not ok:
            if frames:
                frames.append(frames[-1]); neigh.append((frames[-1], frames[-1]))
            continue
        ok2, g = cap.read()
        if ok2:
            pair = (f, g)
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(i) - 1, 0)); ok3, h = cap.read()
            pair = (h, f) if ok3 else (f, f)
        frames.append(f); neigh.append(pair)
    cap.release()
    if not frames:
        return None
    while len(frames) < NF:
        frames.append(frames[-1]); neigh.append((frames[-1], frames[-1]))
    return frames, neigh, float(fps), total

def orig_scores(frames_rgb):
    """Components of the paper's p_t (kept apart for the sensitivity study) and the paper's m_t."""
    comp, md, mf = np.zeros((NF, 3)), np.zeros(NF), np.zeros(NF); prev = None
    for t, fr in enumerate(frames_rgb):
        g = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY); h, w = g.shape
        c = g[h // 4:3 * h // 4, w // 4:3 * w // 4]
        e = cv2.Canny(c, 30, 100) * 0.6 + cv2.Canny(c, 100, 200) * 0.4
        hist = cv2.calcHist([c], [0], None, [256], [0, 256]); hist = hist / (hist.sum() + 1e-10)
        comp[t] = e.sum() / (c.shape[0] * c.shape[1]), np.std(c) / 255.0, -np.sum(hist * np.log2(hist + 1e-10)) / 8.0
        if prev is not None:
            md[t] = cv2.absdiff(prev, g).mean() / 255.0
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, _ = cv2.cartToPolar(fl[..., 0], fl[..., 1]); mf[t] = min(1.0, mag.mean() / 10.0)
        prev = g
    return comp, md, mf

def scale_to(img, side):
    h, w = img.shape[:2]; s = side / max(h, w)
    if s >= 1:
        return img, 1.0
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA), s

def short_flow(neigh, side=640, cell=8):
    """Flow between directly consecutive frames, in detector pixels, averaged on an 8x8 grid: (16, gh, gw, 2)."""
    out = []
    for a, b in neigh:
        a, _ = scale_to(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), side); b, _ = scale_to(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), side)
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        gh, gw = max(1, a.shape[0] // cell), max(1, a.shape[1] // cell)
        out.append(cv2.resize(fl, (gw, gh), interpolation=cv2.INTER_AREA))
    return np.stack(out).astype(np.float16)

def thumb(frames_rgb):
    return np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (16, 16), interpolation=cv2.INTER_AREA) for f in frames_rgb]).astype(np.uint8)
