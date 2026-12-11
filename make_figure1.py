"""Draws Figure 1 of the paper from results/per_dataset_summary.csv (values of Table 2).
Usage: python make_figure1.py   -> results/Figure_1.png and results/Figure_1.pdf"""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
d={"conf":[],"expl":[]}
for r in csv.DictReader(open("results/per_dataset_summary.csv")):
    row=[r["dataset"],int(r["n_rows"]),int(r["n_features"]),float(r["spearman_seed"]),float(r["spearman_sampling"]),float(r["gap_spearman"]),float(r["gap_jaccard5"])]
    d["conf" if r["role"]=="confirmatory" else "expl"].append(row)
rows=[(r,False) for r in d["conf"]]+[(r,True) for r in d["expl"]]
fig,ax=plt.subplots(figsize=(7.2,6.4))
y=0; ys=[]; labs=[]
for grp,(lab) in [("conf","Confirmatory datasets (12)"),("expl","Pilot datasets (6)")]:
    for r in d[grp]:
        ax.plot([r[4],r[3]],[y,y],color="#888",lw=1.4,zorder=1)
        ax.scatter(r[3],y,s=42,color="#111",zorder=3,label="Fixed training set, different seeds" if y==0 else None)
        ax.scatter(r[4],y,s=42,facecolor="white",edgecolor="#111",lw=1.4,marker="s",zorder=3,label="Different training sets, fixed seed" if y==0 else None)
        ys.append(y); labs.append(r[0]); y+=1
    if grp=="conf": ax.axhline(y-0.2,color="#bbb",lw=0.8,ls="--"); y+=0.6
ax.set_yticks(ys); ax.set_yticklabels(labs,fontsize=8.5); ax.invert_yaxis()
ax.set_xlabel("Mean Spearman correlation between SHAP rankings (average of four models)",fontsize=9)
ax.set_xlim(0.68,1.0); ax.grid(axis="x",color="#e5e5e5",lw=0.7); ax.set_axisbelow(True)
for s in ["top","right"]: ax.spines[s].set_visible(False)
ax.text(0.682,-0.9,"Confirmatory datasets",fontsize=8,style="italic",va="bottom")
ax.text(0.682,12.45,"Pilot datasets",fontsize=8,style="italic",va="bottom")
ax.legend(loc="lower left",fontsize=8,frameon=False)
plt.tight_layout(); plt.savefig("results/Figure_1.png",dpi=300); plt.savefig("results/Figure_1.pdf")
