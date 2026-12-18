#!/usr/bin/env python3
"""Build the article figures for the transition-rule study from saved JSON artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
TRANSITION_DIR = ROOT / "artifacts" / "transition_rules_2026_12_17"

RUNS = [
    ("FordB_extratrees.json", "FordB ET"),
    ("FordB_raw_mlp.json", "FordB MLP"),
    ("FreezerRegularTrain_extratrees.json", "Freezer ET"),
    ("FreezerRegularTrain_raw_mlp.json", "Freezer MLP"),
    ("UCI_extratrees.json", "UCI ET"),
    ("UCI_raw_mlp.json", "UCI MLP"),
    ("Wafer_extratrees.json", "Wafer ET"),
    ("Wafer_raw_mlp.json", "Wafer MLP"),
]


def _load(name: str) -> dict:
    return json.loads((TRANSITION_DIR / name).read_text())


def make_three_queues(out: Path) -> None:
    labels, base, global_q, pair, ns = [], [], [], [], []
    for fname, label in RUNS:
        d = _load(fname)
        sel = d["selection"]["selected"]
        labels.append(label)
        base.append(int(d["clean"][sel]["transfer"]))
        global_q.append(int(d["clean"]["global"]["transfer"]))
        pair.append(int(d["clean"]["pair"]["transfer"]))
        ns.append(int(d["clean"]["pair"]["n"]))

    x = range(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10.6, 4.8))
    b1 = ax.bar([i - width for i in x], base, width, label="База (выбранный порядок)")
    b2 = ax.bar(list(x), global_q, width, label="Общая очередь")
    b3 = ax.bar([i + width for i in x], pair, width, label="Очередь A→B")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.annotate(
                f"{int(h)}",
                (rect.get_x() + rect.get_width() / 2.0, h),
                ha="center", va="bottom", fontsize=7.5,
                xytext=(0, 2), textcoords="offset points",
            )
    ax.set_xticks(list(x))
    ax.set_xticklabels([
        f"{lab}\nN={n}" for lab, n in zip(labels, ns)
    ], fontsize=8.5)
    ax.set_ylabel("Число успешных переносов")
    ax.set_title("Сравнение трёх очередей: база, общая очередь и очередь A→B")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def _box(ax, xy, text, width=2.2, height=0.72, fc="#eef3fa"):
    x, y = xy
    ax.add_patch(FancyBboxPatch(
        (x - width / 2, y - height / 2), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.2, edgecolor="#355070", facecolor=fc,
    ))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.5)


def _arrow(ax, start, end, text=""):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=12,
        linewidth=1.2, color="#355070",
        shrinkA=2, shrinkB=2,
    ))
    if text:
        mx = (start[0] + end[0]) / 2.0
        my = (start[1] + end[1]) / 2.0
        ax.text(mx, my + 0.08, text, ha="center", va="bottom", fontsize=8)


def make_replay_flow(out: Path) -> None:
    d = _load("UCI_extratrees.json")
    r = d["replay"]["pair"]
    n_clean = int(d["clean"]["pair"]["n"])
    clean_t = int(r["clean_transfer"])
    replayable = int(r["replayable"])
    retained = int(r["retained"])
    changed = int(r["pair_changed"])
    lost = int(r["lost"])
    recovered = int(r["recovered_fresh"])
    delayed_new = int(d["delayed"]["pair"]["transfer"])

    fig, ax = plt.subplots(figsize=(10.2, 4.2))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    _box(ax, (1.5, 2.2),
         f"Чистый тест\n{clean_t} из {n_clean} окон\n(успешный перенос A→B)")
    _box(ax, (4.3, 2.2),
         f"Пригодны для повтора\n{replayable} из {clean_t}\n(пара A→B сохранилась)")
    _box(ax, (7.2, 2.2),
         f"Сохранена прежняя маска\n{retained} из {replayable}\n(после сдвига на 10 % длины)")
    _arrow(ax, (2.65, 2.2), (3.15, 2.2))
    _arrow(ax, (5.45, 2.2), (6.05, 2.2))
    ax.text(2.88, 2.45, f"{replayable}/{clean_t}", ha="center", fontsize=8)
    ax.text(5.75, 2.45, f"{retained}/{replayable}", ha="center", fontsize=8)

    ax.text(4.3, 0.72,
            f"Сменили пару A→B: {changed} из {clean_t} успешных окон",
            ha="center", fontsize=8.5, color="#8b1e3f")
    ax.text(7.3, 0.72,
            f"Потеряны: {lost} из {replayable}\n"
            f"Восстановлены новым поиском: {recovered} из {replayable}",
            ha="center", fontsize=8.5)
    ax.text(5.1, 3.65,
            f"UCI HAR, ExtraTrees: повтор после задержки; новый поиск дал "
            f"{delayed_new} из {n_clean} окон",
            ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def make_people_deltas(out: Path) -> None:
    d = _load("UCI_extratrees.json")
    people = d["people"]
    deltas_pp = [100.0 * float(v) for v in people["deltas"]]
    mean_pp = 100.0 * float(people["mean"])
    xs = list(range(1, len(deltas_pp) + 1))
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bars = ax.bar(xs, deltas_pp, color="#4c78a8")
    for rect, v in zip(bars, deltas_pp):
        va = "bottom" if v >= 0 else "top"
        off = 2 if v >= 0 else -2
        ax.annotate(
            f"{v:+.2f}", (rect.get_x() + rect.get_width() / 2, v),
            ha="center", va=va, fontsize=8,
            xytext=(0, off), textcoords="offset points",
        )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.axhline(mean_pp, color="#c44e52", linewidth=1.2, linestyle="--",
               label=f"Среднее: {mean_pp:+.2f} п.п. (p={people['p']:.2f})")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{i}" for i in xs])
    ax.set_xlabel("Тестовый участник UCI HAR")
    ax.set_ylabel("Разность J: A→B минус база, п.п.")
    ax.set_title("Парные разности переносов по девяти участникам")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out-dir", type=Path,
        default=ROOT / "docs" / "beacon_2026" / "figures",
    )
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    make_three_queues(args.out_dir / "transition_three_queues.png")
    make_replay_flow(args.out_dir / "transition_replay_flow.png")
    make_people_deltas(args.out_dir / "transition_people_deltas.png")
    print("wrote", args.out_dir)


if __name__ == "__main__":
    main()
