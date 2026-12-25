"""Fig. 1: the trained network (experiments/r2_train.py, class Net) and the separate check."""
from shared import *
from matplotlib.patches import FancyBboxPatch
plt = style()
CO = {"vid": "#DCE8F4", "tcl": "#FBE3D2", "fus": "#E3E3E3", "out": "#FFFFFF"}; ED = {"vid": "#1F5A93", "tcl": "#B5480F", "fus": "#444444", "out": "#444444"}

def box(ax, x, y, w, h, t, k, fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.6", fc=CO[k], ec=ED[k], lw=.9)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.25)

def arr(ax, pts, c="#333333", ls="-"):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot(*zip(a, b), color=c, lw=.9, ls=ls, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", lw=.9, color=c, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7))

def fig1():
    fig=plt.figure(figsize=(6.95,3.05)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(-.5,142.5); ax.set_ylim(0,62); ax.axis('off'); G='#333333'
    box(ax,0,32,13,16,'Video clip,\n16 sampled\nframes','out',7.5)
    box(ax,20,50,29,11,'VideoMAE-B: blocks 1–9\nfrozen, 10–12 fine-tuned','vid',7.5); box(ax,55,50,24,11,'Segment tokens\n$\\mathbf{F}\\in\\mathbb{R}^{8\\times 768}$','vid',7.5)
    box(ax,20,37,29,9,'Person pose: proximity $p_t$','tcl',7.5); box(ax,20,26,29,9,'Short-interval flow: speed $v_t$\nof the selected pair','tcl',7.5); box(ax,20,15,29,9,'Whole-frame change\nand flow: motion $m_t$','tcl',7.5)
    box(ax,55,37,24,9,'Segment TCL values\n$\\mathbf{S}\\in\\mathbb{R}^{8\\times 12}$','tcl',7.5); box(ax,55,17,24,11,'Clip TCL descriptor\n$\\mathbf{z}\\in\\mathbb{R}^{32}$','tcl',7.5)
    box(ax,85,47.5,24,13.5,'8-head attention\nquery and value from $\\mathbf{F}$,\nkey from $\\mathbf{S}$','fus',7.5); box(ax,85,34,24,8,'Gate $1+\\alpha(\\mathbf{e})$','fus',7.5); box(ax,85,17,24,11,'TCL encoder\n$\\mathbf{e}\\in\\mathbb{R}^{256}$','tcl',7.5)
    box(ax,114,43,13.5,18,'Concatenate\nwith $\\mathbf{e}$,\nfusion MLP','fus',7.5); box(ax,131.5,45,10.5,14,'Violence\nor non-\nviolence','out',7.5)
    box(ax,20,1,29,9,'Same network trained\nwithout TCL input','vid',7.5); box(ax,109,1,33,10,'Check: decision without TCL\nagainst $\\phi_r$; conflicts flagged','out',7.5)
    arr(ax,[(13,44),(16.5,44),(16.5,55.5),(20,55.5)])
    for y in (41.5,30.5,19.5): arr(ax,[(13,37),(16.5,37),(16.5,y),(20,y)])
    arr(ax,[(6.5,32),(6.5,5.5),(20,5.5)],ls='--')
    arr(ax,[(49,55.5),(55,55.5)]); arr(ax,[(79,55.5),(85,55.5)])
    for y in (30.5,19.5): ax.plot([49,52],[y,y],color=G,lw=.9)
    ax.plot([52,52],[19.5,41.5],color=G,lw=.9); arr(ax,[(49,41.5),(55,41.5)]); arr(ax,[(52,22.5),(55,22.5)]); arr(ax,[(79,41.5),(82,41.5),(82,51),(85,51)]); arr(ax,[(79,22.5),(85,22.5)]); arr(ax,[(97,28),(97,34)]); arr(ax,[(97,42),(97,47.5)])
    arr(ax,[(109,54),(114,54)]); arr(ax,[(109,22.5),(120.75,22.5),(120.75,43)]); arr(ax,[(127.5,52),(131.5,52)]); arr(ax,[(120.75,22.5),(136.75,22.5),(136.75,45)]); ax.text(128.7,19,'auxiliary output',ha='center',va='center',fontsize=7.5)
    arr(ax,[(67,17),(67,8.5),(109,8.5)],c=ED['tcl'],ls='--'); ax.text(88,9.6,'Risk Score $\\phi_r$, fixed rule',ha='center',va='bottom',fontsize=7.5,color=ED['tcl']); arr(ax,[(49,4),(109,4)],ls='--'); ax.text(79,2.9,'decision',ha='center',va='top',fontsize=7.5)
    return fig

if __name__ == "__main__":
    fig = fig1(); fig.savefig(os.path.join(OUT, "fig1_architecture.pdf"))
