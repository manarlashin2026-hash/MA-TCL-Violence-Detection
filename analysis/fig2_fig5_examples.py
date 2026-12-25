"""Figs. 2 and 5: scores of single RWF-2000 clips drawn on the rated frames. The dataset may not be redistributed, so this script needs
the output of experiments/s2_features.py, s3_contact.py, and s8_label_frames.py in work/ (or in the folder named by EXP_ROOT):
cache/people/*.npz and validity_check/frames/*.jpg. Heads are blurred."""
from shared import *
import cv2, pandas as pd
from PIL import Image
from matplotlib.patches import Rectangle
plt = style(); B = os.environ["EXP_ROOT"] + "/"; F = pd.read_csv(R("analysis_data", "ratings_150_frames.csv"))
# rated frame -> number of its clip in cache/people
FR={48:1137,113:1153,2:464,117:388,57:562}
def pair(fi):
    r=F[F.frame==fi].iloc[0]; z=np.load(B+f'cache/people/{FR[fi]:05d}.npz'); t=int(r.t); q=z['frame'].astype(int)==t; Bx,K=z['box'][q],z['kpt'][q]; h=Bx[:,3]-Bx[:,1] if len(Bx) else []; best=None
    for i in range(len(Bx)):
        for j in range(i+1,len(Bx)):
            if min(h[i],h[j])/max(h[i],h[j])<.5: continue
            ki,kj=K[i][K[i][:,2]>.3][:,:2],K[j][K[j][:,2]>.3][:,:2]; mh=(h[i]+h[j])/2
            if len(ki) and len(kj):
                D=np.linalg.norm(ki[:,None]-kj[None],axis=2); a,b=np.unravel_index(D.argmin(),D.shape); p=1-D.min()/mh
                if best is None or p>best[0]: best=(float(np.clip(p,0,1)),i,j,ki[a],kj[b],mh)
    return r,z,t,Bx,K,best

def blurred(fi):
    r,z,t,Bx,K,b=pair(fi); im=np.asarray(Image.open(B+f'validity_check/frames/{fi:03d}.jpg').convert('RGB')).copy(); g_=cv2.GaussianBlur(im,(0,0),5); m=np.zeros(im.shape[:2],np.uint8)
    for bx,k in zip(Bx,K):
        hh=bx[3]-bx[1]; hd=k[:5][k[:5,2]>.2][:,:2]; c=hd.mean(0) if len(hd) else np.array([(bx[0]+bx[2])/2,bx[1]+.08*hh]); cv2.circle(m,tuple(int(q) for q in c),int(max(8,.09*hh)),255,-1)
    if fi==117: cv2.ellipse(m,(330,45),(42,34),0,0,360,255,-1)      # a head that the detector missed
    im[m>0]=g_[m>0]; return im,r,z,t,Bx,K,b
CP,CV='#1F5A93','#B5480F'; TMv=.0868533
def frame(ax,fi,draw=True):
    im,r,z,t,Bx,K,b=blurred(fi); ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]; ax.set_xlim(0,im.shape[1]); ax.set_ylim(im.shape[0],0)
    for k,bx in enumerate(Bx):
        on=b is not None and k in b[1:3]; ax.add_patch(Rectangle(bx[:2],bx[2]-bx[0],bx[3]-bx[1],fill=False,ec='#FFD400' if on else 'white',lw=1.2 if on else .7))
    if b is not None: ax.plot(*zip(b[3],b[4]),color='#00E5FF',lw=1.4,marker='o',ms=2.5)
    return r,z,t
def tl(ax,row,t0,lab=True):
    x=np.arange(1,17); p,v=d['Pc'][row],d['Mc'][row]; J=(p>.6)&(v>TMv)
    for i in x[J]: ax.axvspan(i-.5,i+.5,color='#F2C9A8',lw=0,zorder=0)
    ax.plot(x,p,color=CP,lw=1.1,marker='o',ms=2.6); ax.plot(x,v,color=CV,lw=1.1,ls='--',marker='s',ms=2.4); ax.axhline(.6,color=CP,lw=.6,ls=':'); ax.axhline(TMv,color=CV,lw=.6,ls=':'); ax.set_xlim(.4,16.6); ax.set_ylim(-.05,1.08); ax.set_xticks([1,4,8,12,16]); ax.set_yticks([0,.5,1]); ax.plot([t0+1],[1.05],marker='v',color='k',ms=4,clip_on=False); return J
LG=lambda: [plt.Line2D([],[],color=CP,marker='o',ms=3,lw=1.1,label='Proximity $p_t$'),plt.Line2D([],[],color=CV,marker='s',ls='--',ms=3,lw=1.1,label='Speed $v_t$'),Rectangle((0,0),1,1,fc='#F2C9A8',label='Both above threshold'),plt.Line2D([],[],color='k',marker='v',ls='',ms=4,label='Frame shown')]

T=[(48,'(a) People at a shop counter'),(113,'(b) Two people walking together'),(2,'(c) Fight at a fuel station'),(117,'(d) Fight, one person detected')]

def fig2():
    fig=plt.figure(figsize=(3.4,3.35)); a1=fig.add_axes([0,.69,.49,.27]); a2=fig.add_axes([.51,.69,.49,.27]); a3=fig.add_axes([.13,.245,.86,.31]); r,z,t=frame(a1,57); fl=z['flow'][t].astype(float); Bx=z['box'][z['frame']==t]; H,W=z['hw']; gh,gw=fl.shape[:2]; mk=np.zeros((gh,gw),bool)
    for x1,y1,x2,y2,_ in Bx: mk[int(y1*gh/H):int(np.ceil(y2*gh/H)),int(x1*gw/W):int(np.ceil(x2*gw/W))]=True
    mg=np.linalg.norm(fl-np.median(fl[~mk],0),axis=2); im=a2.imshow(mg,cmap='magma',extent=(0,W,H,0)); a2.set_xticks([]); a2.set_yticks([]); [s.set_visible(False) for s in a2.spines.values()]
    x0,y0,x1,y1=Bx[:,0].min(),Bx[:,1].min(),Bx[:,2].max(),Bx[:,3].max(); a2.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec='white',lw=1,ls='--'))
    a1.set_title('(a) Pose, smallest gap',fontsize=8,pad=3); a2.set_title('(b) Flow, background removed',fontsize=8,pad=3); J=tl(a3,int(r.clip_row),t); a3.set_xlabel('Sampled frame $t$'); a3.set_ylabel('Score'); a3.set_title('(c) Frame scores and joint evidence',fontsize=8,pad=7)
    fig.legend(handles=LG(),loc='lower center',ncol=2,fontsize=7,frameon=False,bbox_to_anchor=(.55,-.02),columnspacing=1.2,handlelength=2)
    fig.savefig(os.path.join(OUT, "fig2_extraction.pdf")); plt.close(fig)

def fig5():
    fig=plt.figure(figsize=(6.95,2.7))
    for k,(fi,ti) in enumerate(T):
        a=fig.add_axes([.045+k*.2415,.55,.23,.37]); r,z,t=frame(a,fi); a.set_title(ti,fontsize=8,pad=3); b_=fig.add_axes([.045+k*.2415,.235,.23,.235]); J=tl(b_,int(r.clip_row),t); b_.set_xlabel('Sampled frame $t$',labelpad=1); b_.text(.5,-.62,f"Label: {'violence' if r.violent else 'non-violence'}, $\\phi_r$ = {J.sum()}/16",transform=b_.transAxes,ha='center',va='top',fontsize=7.5)
        if k: b_.set_yticklabels([])
        else: b_.set_ylabel('Score')
    fig.legend(handles=LG(),loc='upper center',ncol=4,fontsize=7.5,frameon=False,bbox_to_anchor=(.52,1.075))
    fig.savefig(os.path.join(OUT, "fig5_examples.pdf")); plt.close(fig)

if __name__ == "__main__":
    fig2(); fig5()
