"""Plot the retained matched closed-loop simulation records."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def main():
    methods=["projection_8","projection_16","projection_24","active_face_qp"]
    names=["8 steps","16 steps","24 steps","Active-face QP"]
    sources=[("1.0",ROOT/"results/matched_closed_loop_trials.csv"),("0.2",ROOT/"results/interior_information/matched_closed_loop_trials.csv")]
    fig,axs=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    trials=0;scans=0;unsafe=0
    for i,(fraction,source) in enumerate(sources):
        with source.open(newline="") as f: rows=list(csv.DictReader(f))
        trials+=len(rows);scans+=sum(int(r["scans"]) for r in rows);unsafe+=sum(int(r["unsafe"]) for r in rows)
        for j,scenario in enumerate(["delays","injected_faults"]):
            a=axs[i,j]; groups=[[r for r in rows if r["method"]==m and r["scenario"]==scenario] for m in methods]
            assert all(len(rr)==80 for rr in groups)
            base=np.array([float(r["cost"]) for r in sorted(groups[-1],key=lambda r:int(r["seed"]))])
            costs=[np.array([float(r["cost"]) for r in sorted(rr,key=lambda r:int(r["seed"]))]) for rr in groups]
            diffs=[np.mean(v-base) for v in costs]
            a.barh(names,diffs,color=["#cc8247","#5993a1","#16817d","#28495e"]);a.invert_yaxis();a.margins(x=.29);
            for k,v in enumerate(diffs): a.annotate(f"{v:.2e}",(v,k),xytext=(4,0),textcoords="offset points",va="center",fontsize=9)
            a.axvline(0,color="#536575",lw=.8)
            a.set_title(f"Information fraction {fraction} · {scenario.replace('_',' ')}");a.set_xlabel("Mean paired cost difference vs QP")
            a.ticklabel_format(axis="x",style="sci",scilimits=(-2,2));a.spines[["top","right"]].set_visible(False);a.grid(axis="x",alpha=.2);a.set_axisbelow(True)
    fig.suptitle("Exact actuation budgets · matched simulation trials",fontsize=19,fontweight="bold",color="#142d42")
    fig.get_layout_engine().set(rect=(0,.06,1,.94))
    fig.text(.5,.018,f"{trials:,} policy-trials · {scans:,} recorded scans (across policies/scenarios) · {unsafe} unsafe scans recorded; offline simulation only.",ha="center",fontsize=10,color="#566979")
    out=ROOT/"docs/images/matched-closed-loop.png";out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=150,bbox_inches="tight")
    print(trials,scans,unsafe)
if __name__=="__main__":main()
