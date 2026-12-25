"""Prepares a blind check of the question "is p_t really proximity?": 150 random training frames to be judged by a person.
The page shows no score and no class; validity_check/_key_do_not_open.csv links frames to scores for the later analysis."""
from common import *
import cv2, csv
from video import read_clip

def main():
    o = D("validity_check"); fr = os.path.join(o, "frames")
    if os.path.exists(os.path.join(o, "label.html")):
        return
    os.makedirs(fr, exist_ok=True); z = np.load(D("features", "clips.npz")); d = np.load(D("features", "descriptors.npz")); y = z["label"]; rng = np.random.default_rng(7); n = 75 if not SMOKE else 3
    pick = np.concatenate([rng.permutation(d["train"][y[d["train"]] == c])[:n] for c in (0, 1)]); rng.shuffle(pick); key = []
    for q, i in enumerate(pick):
        t = int(rng.integers(0, 16)); f = read_clip(str(z["video"][i]))[0][t]; s = 640 / max(f.shape[:2]); cv2.imwrite(os.path.join(fr, f"{q:03d}.jpg"), cv2.resize(f, None, fx=s, fy=s))
        key.append(dict(frame=q, clip_row=int(i), t=t, violent=int(y[i]), p_paper=float(d["Po"][i, t]), contact_box=float(d["pbox"][i, t]), contact_keypoints=float(d["pkpt"][i, t]), contact_held=float(d["phold"][i, t])))
    with open(os.path.join(o, "_key_do_not_open.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
    html = """<!doctype html><meta charset=utf-8><title>Frame check</title><style>body{font:18px sans-serif;text-align:center;margin:20px}img{max-height:62vh;max-width:95vw;border:1px solid #888}button{font-size:18px;padding:12px 18px;margin:8px}</style>
<p id=n></p><img id=i><p>In this frame, are at least two people touching or within arm's reach of each other?</p><button onclick=a(1)>1 &ndash; Yes</button><button onclick=a(0)>2 &ndash; No, people are apart</button><button onclick=a(-1)>3 &ndash; Fewer than two people / cannot tell</button><br><button onclick=b()>Back</button><button onclick=s()>Save answers (CSV)</button>
<script>const N=%d,K='matcl_frames';let A={};try{A=JSON.parse(localStorage.getItem(K))||{}}catch(e){}let c=0;while(c<N&&c in A)c++;function v(){if(c>=N){document.getElementById('n').textContent='Finished. Press Save answers.';return}document.getElementById('n').textContent='Frame '+(c+1)+' of '+N;document.getElementById('i').src='frames/'+String(c).padStart(3,'0')+'.jpg'}
function a(x){if(c>=N)return;A[c]=x;try{localStorage.setItem(K,JSON.stringify(A))}catch(e){}c++;v()}function b(){if(c>0)c--;v()}function s(){const t='frame,answer\\n'+Object.keys(A).map(k=>k+','+A[k]).join('\\n');const l=document.createElement('a');l.href=URL.createObjectURL(new Blob([t]));l.download='frame_answers.csv';l.click()}
onkeydown=e=>{if(e.key=='1')a(1);if(e.key=='2')a(0);if(e.key=='3')a(-1)};v()</script>""" % len(pick)
    with open(os.path.join(o, "label.html"), "w", encoding="utf-8") as f:
        f.write(html)
    log("blind frame check prepared")

if __name__ == "__main__":
    main()
