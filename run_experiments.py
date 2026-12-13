"""Run all AOS5 Part B experiments and generate CSV, JSON, and publication-grade figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cutting_stock import (
    generate_random_instance,
    solve_column_generation,
    solve_kantorovich_compact,
)

NAVY = "#162B4D"
TEAL = "#0F766E"
RED = "#B91C1C"
AMBER = "#B45309"
SLATE = "#475569"


def format_pattern(pat: list[int], widths: list[int]) -> str:
    parts = [f"{cnt}x{w}" for cnt, w in zip(pat, widths) if cnt > 0]
    return " + ".join(parts)


def run_detailed_instances(out_dir: Path, fig_dir: Path) -> dict:
    instances = [
        ("worked_example", 100, [45, 36, 31, 14], [97, 610, 395, 211]),
        ("medium_12", *generate_random_instance(n=12, W=500, w_min=50, w_max=250, d_min=5, d_max=40, seed=101)),
        ("large_25", *generate_random_instance(n=25, W=1000, w_min=100, w_max=500, d_min=5, d_max=50, seed=202)),
    ]
    detailed: dict = {}
    for name, W, widths, demands in instances:
        cg = solve_column_generation(W, widths, demands)
        k_lp = sum(w * d for w, d in zip(widths, demands)) / float(W)
        cutting_plan = [
            {
                "pattern_idx": idx + 1,
                "rolls": cnt,
                "pattern": format_pattern(cg.patterns[idx], widths),
                "used_width": sum(a * w for a, w in zip(cg.patterns[idx], widths)),
                "waste": W - sum(a * w for a, w in zip(cg.patterns[idx], widths)),
            }
            for idx, cnt in enumerate(cg.ip_solution)
            if cnt > 0
        ]
        detailed[name] = {
            "W": W,
            "n": len(widths),
            "widths": widths,
            "demands": demands,
            "kantorovich_lp_bound": round(k_lp, 4),
            "cg_lp_bound": round(cg.lp_bound, 4),
            "cg_ip_obj": int(cg.ip_obj),
            "cg_rounded_obj": int(cg.rounded_obj),
            "gap_to_lp_pct": round(cg.gap_to_lp_pct, 4),
            "optimal_certified": cg.optimal_certified,
            "num_iterations": cg.num_iterations,
            "num_patterns": cg.num_patterns,
            "runtime_sec": round(cg.runtime_sec, 5),
            "iterations": [
                {
                    "iter": it.iteration,
                    "lp_obj": round(it.lp_obj, 4),
                    "min_rc": round(it.min_reduced_cost, 6),
                    "num_patterns": it.num_patterns,
                    "new_pattern": format_pattern(it.new_pattern, widths) if it.new_pattern else None,
                }
                for it in cg.iterations
            ],
            "cutting_plan": cutting_plan,
        }
        print(
            f"[Detailed] {name:15s} | n={len(widths):2d} | K-LP={k_lp:7.2f} | "
            f"CG-LP={cg.lp_bound:7.2f} | CG-IP={int(cg.ip_obj):4d} | Round={cg.rounded_obj:4d} | "
            f"iters={cg.num_iterations:2d} | pats={cg.num_patterns:2d} | t={cg.runtime_sec:.4f}s"
        )

    # Figure 1: LP objective convergence for Medium-12 and Large-25
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=180)
    for ax, key, title in [
        (axes[0], "medium_12", "Medium Instance (n = 12, W = 500)"),
        (axes[1], "large_25", "Large Instance (n = 25, W = 1000)"),
    ]:
        d = detailed[key]
        xs = [row["iter"] for row in d["iterations"]]
        ys = [row["lp_obj"] for row in d["iterations"]]
        ax.plot(xs, ys, color=TEAL, linewidth=2.2, marker="o", markersize=3.5, label="RMP LP objective")
        ax.axhline(d["cg_ip_obj"], color=NAVY, linestyle="--", linewidth=1.3, label=f"CG IP = {d['cg_ip_obj']}")
        ax.axhline(
            d["kantorovich_lp_bound"],
            color=RED,
            linestyle=":",
            linewidth=1.4,
            label=f"Kantorovich LP = {d['kantorovich_lp_bound']:.1f}",
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=NAVY)
        ax.set_xlabel("Column Generation Iteration", fontsize=9.5, color=SLATE)
        ax.set_ylabel("Objective Value (Rolls)", fontsize=9.5, color=SLATE)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.2, frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_cg_convergence.png", bbox_inches="tight")
    plt.close(fig)
    return detailed


def run_scalability(out_dir: Path, fig_dir: Path, time_limit: float) -> list[dict]:
    sizes = [10, 20, 40, 80]
    rows: list[dict] = []

    for n in sizes:
        for rep in range(1, 4):
            seed = 1000 * n + rep
            W, widths, demands = generate_random_instance(
                n=n, W=1000, w_min=100, w_max=500, d_min=1, d_max=50, seed=seed
            )
            cg = solve_column_generation(W, widths, demands, ip_time_limit=time_limit)
            kant = solve_kantorovich_compact(W, widths, demands, time_limit=time_limit)

            row = {
                "n": n,
                "instance": rep,
                "seed": seed,
                "W": W,
                "K_ffd": kant.num_rolls_upper,
                "kant_vars": kant.num_vars,
                "kant_constrs": kant.num_constraints,
                "kant_lp": round(kant.lp_relaxation, 2),
                "kant_best": None if kant.best_solution is None else round(kant.best_solution, 2),
                "kant_lb": None if kant.best_lower_bound is None else round(kant.best_lower_bound, 2),
                "kant_gap_pct": None if kant.gap_pct is None else round(kant.gap_pct, 2),
                "kant_time_sec": round(kant.runtime_sec, 4),
                "kant_opt": kant.solved_to_optimality,
                "cg_lp": round(cg.lp_bound, 2),
                "cg_patterns": cg.num_patterns,
                "cg_iters": cg.num_iterations,
                "cg_ip": int(cg.ip_obj),
                "cg_rounded": int(cg.rounded_obj),
                "cg_gap_lp_pct": round(cg.gap_to_lp_pct, 3),
                "cg_opt_cert": cg.optimal_certified,
                "cg_time_sec": round(cg.runtime_sec, 4),
                "time_limit_sec": time_limit,
            }
            rows.append(row)
            print(
                f"[Scale] n={n:2d} #{rep} | K-vars={kant.num_vars:6d} K-LP={kant.lp_relaxation:6.2f} "
                f"K-best={str(row['kant_best']):>6s} K-gap={str(row['kant_gap_pct']):>6s}% K-t={kant.runtime_sec:6.2f}s "
                f"| CG-LP={cg.lp_bound:6.2f} CG-IP={int(cg.ip_obj):4d} pats={cg.num_patterns:3d} CG-t={cg.runtime_sec:.4f}s"
            )

    csv_path = out_dir / "scalability_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Figure 2: Log-scale runtime comparison
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=180)
    k_means, k_mins, k_maxs = [], [], []
    c_means, c_mins, c_maxs = [], [], []
    for n in sizes:
        sub = [r for r in rows if r["n"] == n]
        kt = [max(r["kant_time_sec"], 1e-4) for r in sub]
        ct = [max(r["cg_time_sec"], 1e-4) for r in sub]
        k_means.append(np.mean(kt)); k_mins.append(np.min(kt)); k_maxs.append(np.max(kt))
        c_means.append(np.mean(ct)); c_mins.append(np.min(ct)); c_maxs.append(np.max(ct))

    ax.plot(sizes, k_means, color=RED, marker="s", linewidth=2.2, markersize=6.5, label="Kantorovich Compact ILP (HiGHS)")
    ax.fill_between(sizes, k_mins, k_maxs, color=RED, alpha=0.14)
    ax.plot(sizes, c_means, color=TEAL, marker="o", linewidth=2.2, markersize=6.5, label="Column Generation + Restricted IP")
    ax.fill_between(sizes, c_mins, c_maxs, color=TEAL, alpha=0.18)
    ax.axhline(time_limit, color=SLATE, linestyle="--", linewidth=1.2, label=f"Time Limit ({int(time_limit)} s)")
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xlabel("Number of Item Types (n)", fontsize=10, color=NAVY, fontweight="bold")
    ax.set_ylabel("Runtime in Seconds (log scale)", fontsize=10, color=NAVY, fontweight="bold")
    ax.set_title("Scalability: Column Generation vs. Kantorovich Compact ILP", fontsize=11, fontweight="bold", color=NAVY)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_scalability_runtime.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: LP Relaxation Strength Comparison (Kantorovich LP vs CG LP vs CG IP)
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=180)
    x = np.arange(len(sizes))
    w_bar = 0.25
    k_lp_avg = [np.mean([r["kant_lp"] for r in rows if r["n"] == n]) for n in sizes]
    c_lp_avg = [np.mean([r["cg_lp"] for r in rows if r["n"] == n]) for n in sizes]
    c_ip_avg = [np.mean([r["cg_ip"] for r in rows if r["n"] == n]) for n in sizes]

    ax.bar(x - w_bar, k_lp_avg, width=w_bar, color=RED, alpha=0.85, label="Kantorovich LP (Σ wᵢdᵢ / W)")
    ax.bar(x, c_lp_avg, width=w_bar, color=TEAL, alpha=0.90, label="Column Generation LP Bound")
    ax.bar(x + w_bar, c_ip_avg, width=w_bar, color=NAVY, alpha=0.90, label="Column Generation Integer Solution")
    ax.set_xticks(x)
    ax.set_xticklabels([f"n = {n}" for n in sizes], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Average Rolls (3 instances/size)", fontsize=9.5, color=NAVY, fontweight="bold")
    ax.set_title("LP Relaxation Tightness: Why Column Generation Dominates", fontsize=11, fontweight="bold", color=NAVY)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.3, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_lp_bounds_comparison.png", bbox_inches="tight")
    plt.close(fig)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AOS5 Part B experiments.")
    parser.add_argument("--time-limit", type=float, default=20.0, help="Solver time limit per run in seconds.")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    fig_dir = Path(__file__).resolve().parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    detailed = run_detailed_instances(out_dir, fig_dir)
    scalability = run_scalability(out_dir, fig_dir, time_limit=args.time_limit)

    summary = {"detailed": detailed, "scalability": scalability}
    (out_dir / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved all results to {out_dir} and figures to {fig_dir}.")


if __name__ == "__main__":
    main()
