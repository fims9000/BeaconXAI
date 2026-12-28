#!/usr/bin/env python3
"""Generate Q1 manuscript figures from frozen reports (no data/TEST loading)."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "beacon_2026" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return 100*(c-h), 100*(c+h)

# Fig 1: clean development blocks accuracy vs L4+ (42 rows)
audit = json.loads((ROOT/"artifacts/audit_benchmark_2026_12_19/report.json").read_text())
dev = [r for r in audit["rows"] if r["split_scope"] == "development_train_clean"]
acc = np.array([r["accuracy"]*100 for r in dev]); l4 = np.array([r["l4_rate"]*100 for r in dev])
fig, ax = plt.subplots(figsize=(4.2, 3.2))
ax.scatter(acc, l4, s=18, alpha=0.75, color="#1f77b4", edgecolor="none")
b = np.polyfit(acc, l4, 1); xs = np.linspace(acc.min(), acc.max(), 50)
ax.plot(xs, b[0]*xs+b[1], color="#d62728", lw=1.4)
r = np.corrcoef(acc, l4)[0, 1]
ax.set_xlabel("Classifier accuracy on development block (%)")
ax.set_ylabel("L4+ card validity (%)")
ax.set_title(f"Accuracy is not a positive proxy (n = {len(dev)}, r = {r:.2f})")
ax.set_ylim(bottom=0)
fig.tight_layout(); fig.savefig(OUT/"q1_fig1_accuracy_validity.png", dpi=300); fig.savefig(OUT/"q1_fig1_accuracy_validity.svg"); plt.close(fig)

# Fig 2: v1 clean protocols L3+ and selective precision (Wilson CI)
protos = [
 ("MPAG",29,60,19,21,"pos"),("MTW/H4",83,128,32,32,"pos"),
 ("Flood1/SC6",48,80,19,20,"pos"),("Flood3/SC6",38,80,19,20,"pos"),
 ("SyntheticControl",60,120,58,86,"neg"),("Computers k4",41,60,11,15,"neg"),
 ("DPAG",25,55,11,14,"neg"),("PowerCons",68,120,22,30,"neg"),
 ("Asphalt/PV4",27,80,12,20,"neg"),("Flood2/SC6",12,55,11,14,"neg"),
 ("MIT-BIH",9,80,5,20,"neg2"),("Apnea-ECG",7,60,3,15,"neg2"),("UCI287",42,200,20,50,"neg2"),
]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.6), sharey=True)
ys = np.arange(len(protos))[::-1]
colors = {"pos":"#2ca02c","neg":"#7f7f7f","neg2":"#ff7f0e"}
for y,(name,k,n,hk,hn,kind) in zip(ys, protos):
    lo,hi = wilson(k,n); rate=100*k/n
    a1.plot([lo,hi],[y,y],color=colors[kind],lw=1.4)
    a1.plot(rate,y,"o",color=colors[kind],ms=4)
    lo2,hi2 = wilson(hk,hn); pr=100*hk/hn
    a2.plot([lo2,hi2],[y,y],color=colors[kind],lw=1.4)
    a2.plot(pr,y,"o",color=colors[kind],ms=4)
a1.axvline(30,color="k",ls="--",lw=0.8); a1.set_xlabel("L3+ (%)"); a1.set_title("Absolute validity (criterion 1)")
a2.axvline(80,color="k",ls="--",lw=0.8); a2.set_xlabel("Selective L3+ precision (%)"); a2.set_title("Selective precision")
a1.set_yticks(ys); a1.set_yticklabels([p[0] for p in protos], fontsize=7)
fig.tight_layout(); fig.savefig(OUT/"q1_fig2_v1_protocols.png", dpi=300); fig.savefig(OUT/"q1_fig2_v1_protocols.svg"); plt.close(fig)

# Fig 3: external pooled-transport v2 results
ext = [
 ("PTB-XL fold 10",105,200,3,50,"official C2=6% (scoring flaw)"),
 ("CinC 2017",103,200,33,50,"C2=66% (fixed margin policy)"),
 ("Sleep-EDF",120,200,24,50,"C2=48% (arch4, margin policy)"),
]
fig, ax = plt.subplots(figsize=(5.8, 3.0))
x = np.arange(len(ext))
l3 = [100*k/n for _,k,n,_,_,_ in ext]; lo3=[]; hi3=[]
for _,k,n,_,_,_ in ext:
    a,b=wilson(k,n); lo3.append(100*k/n-a); hi3.append(b-100*k/n)
ax.bar(x-0.18, l3, width=0.34, color="#1f77b4", yerr=[lo3,hi3], capsize=4, label="L3+^pool (criterion 1)")
sel = [100*hk/hn for *_,hk,hn,_ in ext]
ax.bar(x+0.18, sel, width=0.34, color="#ff7f0e", label="selective precision (criterion 2)")
ax.axhline(30,color="#1f77b4",ls="--",lw=0.8); ax.axhline(80,color="#ff7f0e",ls="--",lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([e[0] for e in ext]); ax.set_ylabel("Percent (%)"); ax.set_ylim(0,100)
ax.set_title("External one-shot TESTs: pooled-transport gate v2 (arch4 on Sleep-EDF)")
ax.legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(OUT/"q1_fig3_external_v2.png", dpi=300); fig.savefig(OUT/"q1_fig3_external_v2.svg"); plt.close(fig)
print("wrote figures to", OUT)
