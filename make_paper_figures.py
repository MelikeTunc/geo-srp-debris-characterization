#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regenerate all paper figures (figure1..figure10) at 300 DPI.

Conventions:
  * single-panel figures carry NO in-axes title (the caption describes them);
  * multi-panel figures keep per-panel subtitles, labelled (a) and (b);
  * schematic diagrams carry no title;
  * everything is rendered at 300 DPI into ./figures/.

Usage:
  python make_paper_figures.py --data path/to/space-debris-the-origin
"""
import os, glob, argparse, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import KFold

DEG = np.pi/180.0; AM_CLIP = (-0.5, 1.8); DPI = 300

# Figure geometry rule: a figure must be DRAWN at the width it will be PLACED
# at, otherwise LaTeX rescales it and the type shrinks with it.  In IEEE
# two-column format a single-column figure is 3.5 in wide and a figure* is
# 7.2 in.  Drawing a 6.4 in figure and placing it at \columnwidth scales 11 pt
# type down to 6 pt, below the legibility floor.  The sizes below follow the
# placement used in the manuscript: COL for single-column, WIDE for figure*.
COL, WIDE = 3.5, 7.2
plt.rcParams.update({"font.size": 9, "font.family": "serif",
                     "axes.labelsize": 9, "axes.titlesize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": DPI})

# ----------------------------------------------------------- data + features
def read_file(p): return np.atleast_2d(np.loadtxt(p))
def read_folder(d, k): return [read_file(f) for f in sorted(glob.glob(os.path.join(d, k, "*.dat")))]
def unwrap_deg(a): return np.unwrap(a*DEG)/DEG
def orbital_vectors(arr):
    a=arr[:,1]; e=arr[:,2]; i=arr[:,3]*DEG; ap=arr[:,5]*DEG; ra=arr[:,6]*DEG
    return np.column_stack([a, e*np.cos(ap+ra), e*np.sin(ap+ra), np.sin(i)*np.cos(ra), np.sin(i)*np.sin(ra)])
def drift_rates(arr):
    t=arr[:,0]
    if len(t)>1 and t.max()-t.min()>0:
        dt=t.max()-t.min()
        return ((unwrap_deg(arr[:,6])[-1]-unwrap_deg(arr[:,6])[0])/dt,
                (unwrap_deg(arr[:,5])[-1]-unwrap_deg(arr[:,5])[0])/dt)
    return (0.0, 0.0)
def am_features_scalar(arr):
    a,e,i=arr[:,1],arr[:,2],arr[:,3]; dr,dg=drift_rates(arr)
    return np.array([a.mean(),e.mean(),i.mean(),e.std(),i.std(),e.max()-e.min(),i.max()-i.min(),dr,dg,len(arr)])

# --- Sun-referenced decomposition of the eccentricity vector (paper Sec. IV-B).
# SRP pushes along the Sun direction, which rotates at ~1 deg/day, so the forced
# part of (h,k) averages away in an inertial frame; projecting onto the solar
# direction recovers it.  `phase` is nonzero only for the falsification test.
def sun_longitude(t_days): return np.deg2rad((280.460+0.9856474*t_days)%360.0)
def ecc_vector(arr):
    e=arr[:,2]; ap=arr[:,5]*DEG; ra=arr[:,6]*DEG
    return e*np.cos(ap+ra), e*np.sin(ap+ra)
def sun_frame_features(arr, phase=0.0):
    h,k=ecc_vector(arr); lam=sun_longitude(arr[:,0])+phase
    ep= h*np.cos(lam)+k*np.sin(lam)
    eq=-h*np.sin(lam)+k*np.cos(lam)
    return np.array([ep.mean(),eq.mean(),ep.std(),eq.std()])
def am_features(arr):
    """14-component descriptor used by the primary model: 10 scalar + 4 Sun-frame."""
    return np.concatenate([am_features_scalar(arr), sun_frame_features(arr)])

class Ctx:
    def __init__(self, sats):
        self.satV=[orbital_vectors(s) for s in sats]
        self.SC=np.vstack(self.satV).std(0); self.SC[self.SC==0]=1
        self.amp_e=[np.mean(np.hypot(v[:,1],v[:,2])) for v in self.satV]
        self.amp_i=[np.mean(np.hypot(v[:,3],v[:,4])) for v in self.satV]
        self.a_lo=[s[:,1].min() for s in sats]; self.a_hi=[s[:,1].max() for s in sats]
        self.drift=[drift_rates(s) for s in sats]
    def N(self): return len(self.satV)

def _mind(dv, sv, cols, SC):
    d=dv[:,cols]/SC[cols]; s=sv[:,cols]/SC[cols]
    return np.sqrt(((d[:,None,:]-s[None,:,:])**2).sum(2)).min(1).mean()

def pair_features(dv_raw, dv, sj, ctx, enriched=True):
    sv=ctx.satV[sj]; d=dv/ctx.SC; s=sv/ctx.SC
    D=np.sqrt(((d[:,None,:]-s[None,:,:])**2).sum(2)); nn=D.min(1); arg=D.argmin(1)
    def dm(c): return np.sqrt(((d[:,None,c]-s[None,:,c])**2).sum(2)).min(1).mean()
    base=[nn.mean(),nn.min(),nn.max(),dm([0]),dm([1,2]),dm([3,4]),abs(d[:,0].mean()-s[:,0].mean())]
    if not enriched: return base
    resid=np.abs(d-s[arg]).mean(0); am=dv[:,0].mean()
    inr=1.0 if ctx.a_lo[sj]<=am<=ctx.a_hi[sj] else 0.0
    rng=0.0 if inr else min(abs(am-ctx.a_lo[sj]),abs(am-ctx.a_hi[sj]))/ctx.SC[0]
    de=np.mean(np.hypot(dv[:,1],dv[:,2])); di_=np.mean(np.hypot(dv[:,3],dv[:,4])); dr,dg=drift_rates(dv_raw)
    return base+[inr,rng,abs(de-ctx.amp_e[sj])/ctx.SC[1],abs(di_-ctx.amp_i[sj])/ctx.SC[3],
                 abs(dr-ctx.drift[sj][0]),abs(dg-ctx.drift[sj][1]),resid[0],resid[1],resid[2],resid[3],resid[4]]
def pair_matrix(raws, vecs, ctx, enriched=True):
    nf=len(pair_features(raws[0],vecs[0],0,ctx,enriched)); F=np.zeros((len(vecs),ctx.N(),nf))
    for di in range(len(vecs)):
        for sj in range(ctx.N()): F[di,sj]=pair_features(raws[di],vecs[di],sj,ctx,enriched)
    return F
def cv_topk(F, y, ctx, seed, ntrees=150, want_pred=False):
    n=len(F); t1=t5=0; pred=np.zeros(n,int)
    for tr,te in KFold(5,shuffle=True,random_state=seed).split(np.arange(n)):
        X=[];Y=[]
        for d in tr:
            for sj in range(ctx.N()): X.append(F[d,sj]); Y.append(1 if sj+1==y[d] else 0)
        clf=RandomForestClassifier(ntrees,random_state=0,n_jobs=-1,class_weight="balanced"); clf.fit(np.array(X),np.array(Y))
        for d in te:
            o=np.argsort(clf.predict_proba(F[d])[:,1])[::-1]+1; pred[d]=o[0]
            t1+=o[0]==y[d]; t5+=y[d] in o[:5]
    return (t1/n*100, t5/n*100, pred) if want_pred else (t1/n*100, t5/n*100)

# --------------------------------------------------------------- schematics
def _box(ax,x,y,w,h,t,fc,ec,fs=11):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.015,rounding_size=0.05",fc=fc,ec=ec,lw=1.6))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs)
def _arrow(ax,x1,y1,x2,y2,col="#333",ls="-"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=16,lw=1.5,color=col,linestyle=ls))

def fig_workflow(path):
    f,ax=plt.subplots(figsize=(WIDE,3.4)); ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis("off")
    _box(ax,0.2,2.5,1.9,1,"Data ingestion\n(sat / debris)","#e7eef7","#34618e")
    _box(ax,2.5,2.5,2.0,1,"Vectorial-element\ntransformation","#e7eef7","#34618e")
    _box(ax,4.9,2.5,1.8,1,"Feature\nextraction","#e7eef7","#34618e")
    _box(ax,7.1,4.0,2.7,1.0,"A/m regression","#e3f0e3","#3a8a3a")
    _box(ax,7.1,2.55,2.7,0.9,"Validation\n(CV / hold-out)","#eeeeee","#888888")
    _box(ax,7.1,1.05,2.7,1.0,"Origin ranking","#f3e6da","#a5683a")
    for (a,b,c,d) in [(2.1,3,2.5,3),(4.5,3,4.9,3),(6.7,3,7.1,4.5),(6.7,3,7.1,3),(6.7,3,7.1,1.55)]:
        _arrow(ax,a,b,c,d)
    f.tight_layout(); f.savefig(path,dpi=DPI,bbox_inches="tight"); plt.close(f)

def fig_physics(path):
    f,ax=plt.subplots(figsize=(WIDE,3.0)); ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis("off")
    _box(ax,0.2,2.3,2.5,1.4,"Solar radiation\npressure ~ Cr(A/m)","#fbeecb","#b9942a")
    _box(ax,3.2,4.0,3.0,1.0,"Eccentricity / inclination\nvector excursions","#e7eef7","#34618e")
    _box(ax,3.2,1.0,3.0,1.0,"Engineered\nphysics features","#e7eef7","#34618e")
    _box(ax,6.8,2.3,2.9,1.4,"Ensemble models\n(A/m + attribution)","#e3f0e3","#3a8a3a")
    _arrow(ax,2.7,3.2,3.2,4.5); _arrow(ax,2.7,2.8,3.2,1.5)
    _arrow(ax,6.2,4.5,6.8,3.3); _arrow(ax,6.2,1.5,6.8,2.7)
    f.tight_layout(); f.savefig(path,dpi=DPI,bbox_inches="tight"); plt.close(f)

def fig_backprop(path):
    f,ax=plt.subplots(figsize=(WIDE,3.0)); ax.set_xlim(0,15.2); ax.set_ylim(0,7); ax.axis("off")
    # inputs
    _box(ax,0.2,4.6,2.5,1.1,"Debris last-epoch\nstate (a, e, i, ...)","#e7eef7","#34618e",fs=9.5)
    _box(ax,0.2,2.7,2.5,1.1,"Estimated Cr(A/m)\n(Section 7)","#e3f0e3","#3a8a3a",fs=9.5)
    # force-model container; label ABOVE with a clear gap
    fx,fy,fw,fh=3.1,1.0,3.3,5.0
    ax.add_patch(FancyBboxPatch((fx,fy),fw,fh,boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc="#f7f3e8",ec="#b9942a",lw=1.8))
    ax.text(fx+fw/2,fy+fh+0.30,"Force model",ha="center",va="bottom",fontsize=12,fontweight="bold",style="italic")
    # wider sub-boxes (smaller inner padding so they nearly fill the container)
    pad=0.15
    for k,lab in enumerate(["Two-body (Kepler)","J2 + C22 / S22 tesseral","Sun + Moon third body","SRP  (uses Cr(A/m))"]):
        _box(ax,fx+pad,fy+fh-0.95-k*1.05,fw-2*pad,0.78,lab,"#fdf6e3","#b9942a",fs=9)
    # propagator
    _box(ax,7.9,3.05,3.3,1.7,"Backward numerical\npropagator\n(RK / Heyoka)","#eef0f2","#777777",fs=9.5)
    # outputs
    _box(ax,12.0,4.6,3.1,1.1,"Trajectory\ncoincidence test","#e7eef7","#34618e",fs=9.5)
    _box(ax,12.0,2.7,3.1,1.1,"Parent\nidentification","#f3e6da","#a5683a",fs=9.5)
    # main flow
    _arrow(ax,2.7,5.15,3.1,4.55); _arrow(ax,2.7,3.25,3.1,2.95)
    _arrow(ax,6.4,4.25,7.9,4.05)
    _arrow(ax,11.2,4.05,12.0,5.05); _arrow(ax,11.2,3.75,12.0,3.35)
    _arrow(ax,13.55,4.6,13.55,3.8,col="#a5683a")
    # feedback loop in the gap (6.4..7.9)
    ax.add_patch(FancyArrowPatch((7.9,3.45),(6.4,3.05),arrowstyle="-|>",mutation_scale=14,lw=1.4,
                                 color="#999999",linestyle=(0,(5,3)),connectionstyle="arc3,rad=0.30"))
    ax.text(7.15,2.45,"evaluate\nacceleration",ha="center",va="center",fontsize=9,color="#555555",
            bbox=dict(boxstyle="round,pad=0.18",fc="white",ec="none"))
    f.savefig(path,dpi=DPI,bbox_inches="tight"); plt.close(f)

# ---------------------------------------------------------------------- main
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="space-debris-the-origin")
    ap.add_argument("--out",default="figures"); ap.add_argument("--seeds",type=int,default=8)
    args,_=ap.parse_known_args(); os.makedirs(args.out,exist_ok=True)
    P=lambda n: os.path.join(args.out,"figure%d.png"%n)

    sat=read_folder(args.data,"sat"); tr=read_folder(args.data,"deb_train"); te=read_folder(args.data,"deb_test")
    lab=np.loadtxt(os.path.join(args.data,"labels_train.dat")); y=lab[:,0].astype(int); yam=lab[:,1]
    ctx=Ctx(sat); dV=[orbital_vectors(d) for d in tr]

    # figure1: element space (no title)
    f=plt.figure(figsize=(COL,2.7))
    plt.scatter([s[:,1].mean() for s in sat],[s[:,3].mean() for s in sat],s=30,alpha=.8,label="Satellites",edgecolor="k",linewidth=.3)
    plt.scatter([d[:,1].mean() for d in tr],[d[:,3].mean() for d in tr],s=18,marker="^",alpha=.6,label="Debris (train)")
    plt.xlabel("Mean inclination (deg)"); plt.ylabel("Mean semi-major axis (km)"); plt.legend()
    f.tight_layout(); f.savefig(P(1),dpi=DPI,bbox_inches="tight"); plt.close(f)

    # figure2, figure3: schematics
    fig_workflow(P(2)); fig_physics(P(3))

    # figure4: A/m predicted vs true (no title)
    Xam=np.array([am_features(d) for d in tr]); ylog=np.log10(yam); oof=np.zeros(len(Xam))
    for a,b in KFold(5,shuffle=True,random_state=0).split(Xam):
        m=RandomForestRegressor(300,random_state=0,n_jobs=-1); m.fit(Xam[a],ylog[a]); oof[b]=np.clip(m.predict(Xam[b]),*AM_CLIP)
    f=plt.figure(figsize=(COL,COL)); plt.scatter(ylog,oof,s=20,alpha=.6,edgecolor="k",linewidth=.3); plt.plot([-.6,1.9],[-.6,1.9],"r--",lw=1)
    plt.xlabel("True log$_{10}$(A/m)"); plt.ylabel("Predicted log$_{10}$(A/m)")
    f.tight_layout(); f.savefig(P(4),dpi=DPI,bbox_inches="tight"); plt.close(f)

    # figure_sun: physical validation of the Sun-referenced decomposition.
    # (a) arc-mean Sun-aligned eccentricity component vs the true ratio;
    # (b) rank correlation as the assumed solar longitude is offset, with the
    #     band obtained when each object is given an independent random phase.
    try:
        from scipy.stats import spearmanr
        epar=np.array([sun_frame_features(d)[0] for d in tr])
        rho=spearmanr(epar,ylog).statistic
        degs=np.arange(0,361,15.0)
        sweep=[spearmanr(np.array([sun_frame_features(d,np.deg2rad(g))[0] for d in tr]),ylog).statistic for g in degs]
        rng=np.random.default_rng(0)
        rand=[spearmanr(np.array([sun_frame_features(d,p)[0] for d,p in
                                  zip(tr,rng.uniform(0,2*np.pi,len(tr)))]),ylog).statistic
              for _ in range(200)]
        f,ax=plt.subplots(1,2,figsize=(WIDE,2.9))
        ax[0].scatter(epar,ylog,s=20,alpha=.6,edgecolor="k",linewidth=.3)
        ax[0].set_xlabel(r"Arc mean of $e_\parallel$"); ax[0].set_ylabel("True log$_{10}$(A/m)")
        ax[0].set_title("(a) Spearman $\\rho$ = %+.2f"%rho,loc="left")
        ax[1].axhspan(np.min(rand),np.max(rand),color="0.8",label="random phase")
        ax[1].plot(degs,sweep,marker="o",ms=3); ax[1].axhline(0,color="k",lw=.6)
        ax[1].set_xlabel("Assumed solar-longitude offset (deg)"); ax[1].set_ylabel(r"Spearman $\rho$")
        ax[1].set_title("(b) phase sweep",loc="left"); ax[1].legend(frameon=False)
        f.tight_layout(); f.savefig(os.path.join(args.out,"figure_sun.png"),dpi=DPI,bbox_inches="tight"); plt.close(f)
    except ImportError:
        print("scipy unavailable; Sun-frame validation figure skipped")

    # per-seed CV arrays (hybrid Fh, enriched Fz) -> figure5 means + figure6 boxplots
    Fh=pair_matrix(tr,dV,ctx,enriched=False); Fz=pair_matrix(tr,dV,ctx,enriched=True)
    H=np.array([cv_topk(Fh,y,ctx,s) for s in range(args.seeds)])
    E=np.array([cv_topk(Fz,y,ctx,s) for s in range(args.seeds)])
    # naive + physics
    naive=np.mean([ (np.argmin([_mind(dV[di],ctx.satV[sj],[0,1,3],ctx.SC) for sj in range(ctx.N())])+1)==y[di] for di in range(len(tr))])*100
    pt1=pt5=0
    for di in range(len(tr)):
        m=np.array([_mind(dV[di],ctx.satV[sj],[0,1,2,3,4],ctx.SC) for sj in range(ctx.N())]); o=np.argsort(m)+1
        pt1+=o[0]==y[di]; pt5+=y[di] in o[:5]
    pt1=pt1/len(tr)*100; pt5=pt5/len(tr)*100

    # figure5: accuracy by method (no title)
    f=plt.figure(figsize=(COL,2.7)); x=np.arange(4); w=.38
    t1=[naive,pt1,H[:,0].mean(),E[:,0].mean()]; t5=[np.nan,pt5,H[:,1].mean(),E[:,1].mean()]
    plt.bar(x-w/2,t1,w,label="Top-1"); plt.bar(x+w/2,t5,w,label="Top-5"); plt.axhline(1,ls=":",c="gray",label="Random top-1")
    plt.xticks(x,["A: Naive","B: Physics","C: Hybrid","C+: Enriched"]); plt.ylabel("Accuracy (%)"); plt.legend()
    f.tight_layout(); f.savefig(P(5),dpi=DPI,bbox_inches="tight"); plt.close(f)

    # figure6: boxplots, panel labels (a)/(b), no suptitle
    f,ax=plt.subplots(1,2,figsize=(COL,3.4))
    ax[0].boxplot([H[:,0],E[:,0]],labels=["Hybrid","Enriched"]); ax[0].set_ylabel("Top-1 accuracy (%)")
    ax[0].set_title("(a) Top-1 (n.s., Wilcoxon p$\\approx$1.0)")
    ax[1].boxplot([H[:,1],E[:,1]],labels=["Hybrid","Enriched"]); ax[1].set_ylabel("Top-5 accuracy (%)")
    ax[1].set_title("(b) Top-5 (n.s., Wilcoxon p$\\approx$0.23)")
    f.tight_layout(); f.savefig(P(6),dpi=DPI,bbox_inches="tight"); plt.close(f)

    # figure7: confusion matrix (binned), no title
    _,_,pred=cv_topk(Fz,y,ctx,0,ntrees=200,want_pred=True)
    B=10; M=np.zeros((B,B)); edges=np.linspace(1,101,B+1)
    for d in range(len(y)): M[min(B-1,(y[d]-1)//10),min(B-1,(pred[d]-1)//10)]+=1
    f=plt.figure(figsize=(COL,3.1)); im=plt.imshow(M,cmap="Blues",origin="lower"); plt.colorbar(im,label="Number of debris")
    plt.xlabel("Predicted satellite group (1-10)"); plt.ylabel("True satellite group (1-10)")
    lbl=[f"{int(edges[i])}-{int(edges[i+1])-1}" for i in range(B)]
    plt.xticks(range(B),lbl,rotation=90,fontsize=7); plt.yticks(range(B),lbl,fontsize=7)
    f.tight_layout(); f.savefig(P(7),dpi=DPI,bbox_inches="tight"); plt.close(f)

    # figure8: feature importance (no title)
    Xa=[];Ya=[]
    for d in range(len(Fz)):
        for sj in range(ctx.N()): Xa.append(Fz[d,sj]); Ya.append(1 if sj+1==y[d] else 0)
    clf=RandomForestClassifier(300,random_state=0,n_jobs=-1,class_weight="balanced"); clf.fit(np.array(Xa),np.array(Ya))
    names=["nn_mean","nn_min","nn_max","d_a","d_evec","d_ivec","da_mean","in_range","range_dist",
           "amp_e_diff","amp_i_diff","drift_raan","drift_argp","res_a","res_ex","res_ey","res_ix","res_iy"]
    lm={"res_ix":"Incl-vector residual (i_x)","d_ivec":"Incl-vector distance","res_ey":"Ecc-vector residual (e_y)",
        "drift_raan":"RAAN drift difference","amp_e_diff":"Ecc-vector amplitude diff","nn_min":"Min trajectory distance",
        "res_iy":"Incl-vector residual (i_y)","drift_argp":"Arg-perigee drift diff","d_evec":"Ecc-vector distance",
        "nn_mean":"Mean trajectory distance","res_ex":"Ecc-vector residual (e_x)","d_a":"Semi-major-axis distance",
        "da_mean":"Mean a difference","range_dist":"a-range distance","amp_i_diff":"Incl-vector amplitude diff",
        "in_range":"a-range membership","res_a":"a residual","nn_max":"Max trajectory distance"}
    imp=clf.feature_importances_; order=np.argsort(imp)[::-1][:10]
    f=plt.figure(figsize=(COL,2.9)); plt.barh([lm[names[i]] for i in order][::-1],[imp[i] for i in order][::-1])
    plt.xlabel("Relative importance"); f.tight_layout(); f.savefig(P(8),dpi=DPI,bbox_inches="tight"); plt.close(f)

    # figure9: test distributions, panel labels (a)/(b), no suptitle
    dV_te=[orbital_vectors(d) for d in te]; Fz_te=pair_matrix(te,dV_te,ctx,enriched=True)
    origin=[int(np.argmax(clf.predict_proba(Fz_te[di])[:,1]))+1 for di in range(len(te))]
    am_te=10**np.clip(RandomForestRegressor(300,random_state=0,n_jobs=-1).fit(Xam,ylog).predict(np.array([am_features(d) for d in te])),*AM_CLIP)
    f,ax=plt.subplots(1,2,figsize=(WIDE,2.6))
    ax[0].hist(am_te,bins=20,edgecolor="white"); ax[0].set_xlabel("Predicted area-to-mass ratio (m$^2$/kg)"); ax[0].set_ylabel("Number of debris"); ax[0].set_title("(a) Predicted A/m distribution (test set)")
    ax[1].hist(origin,bins=20,edgecolor="white"); ax[1].set_xlabel("Predicted source satellite ID"); ax[1].set_ylabel("Number of debris"); ax[1].set_title("(b) Predicted origin distribution (test set)")
    f.tight_layout(); f.savefig(P(9),dpi=DPI,bbox_inches="tight"); plt.close(f)

    # figure10: schematic
    fig_backprop(P(10))
    print("All 10 figures written to '%s/' at %d DPI."%(args.out,DPI))

if __name__=="__main__":
    main()
