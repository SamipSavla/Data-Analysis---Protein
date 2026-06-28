"""
generate_preview.py — headless run of the full analysis.
Exports static PNG figures + metrics.json into ./preview so results are viewable
without launching Streamlit ("run it over here as well").

Usage:  python generate_preview.py
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

import core

OUT = os.path.join(os.path.dirname(__file__), "preview")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.grid": True,
                     "grid.alpha": .25, "axes.spines.top": False, "axes.spines.right": False})
GREEN, GREY, AMBER, RED, BLUE = "#2E7D32", "#90A4AE", "#F9A825", "#C62828", "#1565C0"

df = core.load_data()
dfr = core.add_readable(df)

# ---------------------------------------------------------------- 1 intent dist
fig, ax = plt.subplots(figsize=(7,4))
counts = dfr["Q21_Intent"].value_counts().sort_index()
colors = [GREY if i < 4 else GREEN for i in counts.index]
ax.bar(counts.index, counts.values, color=colors)
ax.set_title("Purchase-Intent distribution (Q21)")
ax.set_xlabel("Intent (1=very unlikely → 5=very likely)"); ax.set_ylabel("Respondents")
for i,v in zip(counts.index, counts.values): ax.text(i, v+3, str(v), ha="center")
fig.tight_layout(); fig.savefig(f"{OUT}/01_intent_distribution.png"); plt.close(fig)

# ---------------------------------------------------------------- 2 cross-tabs
fig, axes = plt.subplots(1, 2, figsize=(12,4.5))
for ax, (col, order, title) in zip(axes, [
        ("Income", list(core.INCOME.values()), "% High Intent by Income"),
        ("Diet",   list(core.DIET.values()),   "% High Intent by Diet")]):
    ct = pd.crosstab(dfr[col], dfr["Intent_High"]).reindex(order)
    rate = (ct[1]/ct.sum(axis=1)*100)
    ax.bar(range(len(rate)), rate.values, color=GREEN)
    ax.axhline(df["Intent_High"].mean()*100, color=RED, ls="--", lw=1, label="overall avg")
    ax.set_xticks(range(len(rate))); ax.set_xticklabels(rate.index, rotation=20, ha="right")
    ax.set_title(title); ax.set_ylabel("% High Intent"); ax.legend()
    for i,v in enumerate(rate.values): ax.text(i, v+0.5, f"{v:.0f}%", ha="center")
fig.tight_layout(); fig.savefig(f"{OUT}/02_crosstabs.png"); plt.close(fig)

# ---------------------------------------------------------------- 3 drivers
dom, ds = core.dominant_driver(df)
work = dfr.copy(); work["Driver"] = dom.values
share = work["Driver"].value_counts(normalize=True)
conv = work.groupby("Driver")["Intent_High"].mean().reindex(share.index)
fig, axes = plt.subplots(1, 2, figsize=(12,4.5))
axes[0].barh(share.index[::-1], share.values[::-1]*100, color=GREEN)
axes[0].set_title("Market share by dominant driver"); axes[0].set_xlabel("% of respondents")
for i,v in enumerate(share.values[::-1]*100): axes[0].text(v+0.5, i, f"{v:.0f}%", va="center")
axes[1].scatter(share.values*100, conv.values*100, s=180, color=GREEN, alpha=.8)
for n,x,y in zip(share.index, share.values*100, conv.values*100):
    axes[1].annotate(n, (x,y), textcoords="offset points", xytext=(0,8), ha="center", fontsize=8)
axes[1].set_xlabel("Segment size (%)"); axes[1].set_ylabel("% High Intent")
axes[1].set_title("Driver attractiveness: size vs conversion")
fig.tight_layout(); fig.savefig(f"{OUT}/03_drivers.png"); plt.close(fig)

# ---------------------------------------------------------------- models
res, meta = core.train_and_evaluate(df)
names = list(res.keys())

# 4 metric bars
fig, ax = plt.subplots(figsize=(10,5))
metrics = ["train_acc","test_acc","precision","recall","f1"]
labels = ["Train Acc","Test Acc","Precision","Recall","F1"]
x = np.arange(len(names)); w = 0.16
pal = ["#1B5E20","#388E3C","#66BB6A","#A5D6A7","#C8E6C9"]
for i,(m,lab) in enumerate(zip(metrics,labels)):
    ax.bar(x+(i-2)*w, [res[n][m] for n in names], w, label=lab, color=pal[i])
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0,1); ax.set_ylabel("Score")
ax.set_title("Classification metrics by model"); ax.legend(ncol=5, fontsize=8, loc="lower center")
fig.tight_layout(); fig.savefig(f"{OUT}/04_model_metrics.png"); plt.close(fig)

# 5 ROC
fig, ax = plt.subplots(figsize=(6.5,6))
for n,c in zip(names,[GREEN,AMBER,BLUE,RED]):
    ax.plot(res[n]["fpr"], res[n]["tpr"], color=c, lw=2, label=f"{n} (AUC={res[n]['roc_auc']:.2f})")
ax.plot([0,1],[0,1],"--",color=GREY,label="Chance")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC curves — model stability"); ax.legend(loc="lower right", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/05_roc.png"); plt.close(fig)

# 6 confusion matrices 2x2
fig = plt.figure(figsize=(11,9)); gs = gridspec.GridSpec(2,2, hspace=.35, wspace=.25)
for k,n in enumerate(names):
    ax = fig.add_subplot(gs[k]); cm = res[n]["cm"]; tot = cm.sum()
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Pred Low","Pred High"]); ax.set_yticklabels(["True Low","True High"])
    ax.set_title(f"{n}  (AUC={res[n]['roc_auc']:.2f})")
    for a in range(2):
        for b in range(2):
            ax.text(b,a, f"{cm[a,b]}\n({cm[a,b]/tot*100:.1f}%)", ha="center", va="center",
                    color="white" if cm[a,b]>cm.max()*0.5 else "black", fontsize=11)
fig.suptitle("Confusion matrices (count and % of test set)", y=0.98, fontsize=13)
fig.savefig(f"{OUT}/06_confusion_matrices.png"); plt.close(fig)

# 7 FP/FN
fig, ax = plt.subplots(figsize=(9,4.5))
x = np.arange(len(names)); w=0.35
ax.bar(x-w/2, [res[n]["fp_pct"] for n in names], w, label="False Positive %", color=AMBER)
ax.bar(x+w/2, [res[n]["fn_pct"] for n in names], w, label="False Negative %", color=RED)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("% of test predictions")
ax.set_title("False-positive vs false-negative contribution"); ax.legend()
for i,n in enumerate(names):
    ax.text(i-w/2, res[n]["fp_pct"]+0.2, f"{res[n]['fp_pct']:.1f}", ha="center", fontsize=8)
    ax.text(i+w/2, res[n]["fn_pct"]+0.2, f"{res[n]['fn_pct']:.1f}", ha="center", fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/07_fp_fn.png"); plt.close(fig)

# 8 feature importance (RF)
imp = res["Random Forest"]["importances"].head(15)[::-1]
fig, ax = plt.subplots(figsize=(8,6))
ax.barh(imp.index, imp.values, color=GREEN)
ax.set_title("Top 15 predictors of High Intent (Random Forest)"); ax.set_xlabel("Importance")
fig.tight_layout(); fig.savefig(f"{OUT}/08_feature_importance.png"); plt.close(fig)

# ---------------------------------------------------------------- metrics.json
summary = {n:{"train_acc":round(res[n]["train_acc"],4),"test_acc":round(res[n]["test_acc"],4),
              "precision":round(res[n]["precision"],4),"recall":round(res[n]["recall"],4),
              "f1":round(res[n]["f1"],4),"roc_auc":round(res[n]["roc_auc"],4),
              "fp_pct":round(res[n]["fp_pct"],2),"fn_pct":round(res[n]["fn_pct"],2),
              "confusion_matrix":res[n]["cm"].tolist()} for n in names}
out = {"meta":meta, "models":summary,
       "driver_share":{k:round(v,4) for k,v in share.items()},
       "driver_conversion":{k:round(float(v),4) for k,v in conv.items()},
       "overall_high_intent":round(float(df["Intent_High"].mean()),4)}
with open(f"{OUT}/metrics.json","w") as f: json.dump(out, f, indent=2)

print("Preview generated in ./preview")
print(json.dumps({n:{"test_acc":summary[n]["test_acc"],"f1":summary[n]["f1"],
                     "roc_auc":summary[n]["roc_auc"]} for n in names}, indent=2))
print("Overall high-intent: %.1f%%"%(df["Intent_High"].mean()*100))
print("Top driver share:", share.idxmax(), f"{share.max()*100:.0f}%",
      "| Top conversion:", conv.idxmax(), f"{conv.max()*100:.0f}%")
