"""AOS5 Part B — Run required experiments, export clean CSV tables, and generate the 2 required plots."""

from __future__ import annotations

import argparse
import csv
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
SLATE = "#475569"


def format_pattern(pat: list[int], widths: list[int]) -> str:
    return " + ".join(f"{cnt}x{w}" for cnt, w in zip(pat, widths) if cnt > 0)


def run_part1_experiments(out_dir: Path, fig_dir: Path) -> None:
    """Part B (Experiments): 3 instances (#1 hand-checkable n=4, #2 n=12, #3 n=25)."""
    instances = [
        (1, 100, [45, 36, 31, 14], [97, 610, 395, 211]),
        (2, *generate_random_instance(n=12, W=500, w_min=50, w_max=250, d_min=5, d_max=40, seed=101)),
        (3, *generate_random_instance(n=25, W=1000, w_min=100, w_max=500, d_min=5, d_max=50, seed=202)),
    ]

    cutting_plan_rows: list[list] = []
    plot_data: list[tuple[int, int, int, list[int], list[float], float, float]] = []

    for idx, W, widths, demands in instances:
        cg = solve_column_generation(W, widths, demands)
        k_lp = sum(w * d for w, d in zip(widths, demands)) / float(W)

        # Per-iteration CSV (LP objective, most negative reduced cost, # patterns, duals)
        iter_csv = out_dir / f"instance{idx}_iterations.csv"
        with iter_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if idx == 1:
                writer.writerow([
                    "Iteration", "Num_Patterns", "LP_Objective",
                    "Most_Neg_Reduced_Cost", "Duals_pi_1_to_4", "Best_New_Pattern",
                ])
                for it in cg.iterations:
                    duals_str = "(" + ", ".join(f"{d:.3f}" for d in it.duals) + ")"
                    pat_str = format_pattern(it.new_pattern, widths) if it.new_pattern else "none (stop)"
                    writer.writerow([
                        it.iteration, it.num_patterns, f"{it.lp_obj:.2f}",
                        f"{it.min_reduced_cost:.4f}", duals_str, pat_str,
                    ])
            else:
                writer.writerow([
                    "Iteration", "Num_Patterns", "LP_Objective",
                    "Most_Neg_Reduced_Cost", "Best_New_Pattern",
                ])
                for it in cg.iterations:
                    pat_str = format_pattern(it.new_pattern, widths) if it.new_pattern else "none (stop)"
                    writer.writerow([
                        it.iteration, it.num_patterns, f"{it.lp_obj:.4f}",
                        f"{it.min_reduced_cost:.6f}", pat_str,
                    ])

        # Cutting plan rows (which patterns are used and how many times)
        for p_idx, rolls in enumerate(cg.ip_solution):
            if rolls > 0:
                used = sum(a * w for a, w in zip(cg.patterns[p_idx], widths))
                cutting_plan_rows.append([
                    f"#{idx}", W, len(widths), f"{cg.lp_bound:.2f}",
                    int(cg.ip_obj), int(cg.rounded_obj), f"{cg.gap_to_lp_pct:.2f}%",
                    f"p{p_idx + 1}", rolls, format_pattern(cg.patterns[p_idx], widths),
                    used, W - used,
                ])

        plot_data.append((
            idx, len(widths), W,
            [it.iteration for it in cg.iterations],
            [it.lp_obj for it in cg.iterations],
            cg.lp_bound, k_lp,
        ))
        print(
            f"[Instance #{idx}] n={len(widths):2d}, W={W:4d} | LP={cg.lp_bound:6.2f} | "
            f"CG-IP={int(cg.ip_obj):3d} | Round={cg.rounded_obj:3d} | "
            f"Gap={cg.gap_to_lp_pct:.2f}% | Iters={cg.num_iterations:2d} | Pats={cg.num_patterns:2d}"
        )

    # Save explicit cutting plans CSV
    cp_csv = out_dir / "cutting_plans.csv"
    with cp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Instance", "W", "n", "LP_Bound", "CG_IP", "Rounding", "Gap_Pct",
            "Pattern_ID", "Rolls_Used", "Pattern_Content", "Used_Width", "Waste_Per_Roll",
        ])
        writer.writerows(cutting_plan_rows)

    # Plot 1 (Required): LP objective over the iterations for Instances #1, #2, #3
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=220)
    fig.patch.set_facecolor("white")
    for ax, (idx, n, W, xs, ys, cg_lp, k_lp) in zip(axes, plot_data):
        ax.plot(xs, ys, color=NAVY, marker="o", markersize=(5 if len(xs) <= 15 else 2.5), linewidth=2.0, label="RMP LP")
        ax.axhline(cg_lp, color=TEAL, linestyle="--", linewidth=1.3, label=f"CG-LP = {cg_lp:.2f}")
        ax.axhline(k_lp, color=RED, linestyle=":", linewidth=1.3, label=f"K-LP = {k_lp:.2f}")
        ax.set_title(f"Instance #{idx} (n = {n}, W = {W})", fontsize=10, fontweight="bold", color=NAVY, pad=7)
        ax.set_xlabel("Iteration", fontsize=9, color=SLATE)
        if ax is axes[0]:
            ax.set_ylabel("LP objective (rolls)", fontsize=9, color=SLATE)
        ax.grid(True, alpha=0.25, color="#94A3B8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8, colors=SLATE)
        ax.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper right")

    plt.tight_layout(pad=1.2)
    fig.savefig(fig_dir / "fig1_cg_convergence.png", dpi=220, facecolor="white")
    plt.close(fig)


def run_part2_scalability(out_dir: Path, fig_dir: Path, time_limit: float) -> None:
    """Part B (Compact ILP and scalability): n in {10, 20, 40, 80}, 3 random instances per size."""
    sizes = [10, 20, 40, 80]
    rows: list[dict] = []

    for n in sizes:
        for rep in range(1, 4):
            seed = 1000 * n + rep
            W, widths, demands = generate_random_instance(
                n=n, W=1000, w_min=100, w_max=500, d_min=1, d_max=50, seed=seed,
            )
            cg = solve_column_generation(W, widths, demands, ip_time_limit=time_limit)
            kant = solve_kantorovich_compact(W, widths, demands, time_limit=time_limit)

            row = {
                "n": n,
                "instance": f"#{rep}",
                "kant_vars": kant.num_vars,
                "kant_constrs": kant.num_constraints,
                "kant_lp": round(kant.lp_relaxation, 2),
                "kant_best": None if kant.best_solution is None else round(kant.best_solution, 2),
                "kant_lb": None if kant.best_lower_bound is None else round(kant.best_lower_bound, 2),
                "kant_gap_pct": None if kant.gap_pct is None else round(kant.gap_pct, 2),
                "kant_time_sec": round(kant.runtime_sec, 4),
                "cg_lp": round(cg.lp_bound, 2),
                "cg_patterns": cg.num_patterns,
                "cg_ip": int(cg.ip_obj),
                "cg_rounded": int(cg.rounded_obj),
                "cg_gap_lp_pct": round(cg.gap_to_lp_pct, 3),
                "cg_time_sec": round(cg.runtime_sec, 4),
            }
            rows.append(row)
            print(
                f"[Scale] n={n:2d} #{rep} | K-vars={kant.num_vars:5d} K-LP={kant.lp_relaxation:6.2f} "
                f"K-best={str(row['kant_best']):>5s} K-t={kant.runtime_sec:5.2f}s | "
                f"CG-LP={cg.lp_bound:6.2f} CG-IP={int(cg.ip_obj):3d} Pats={cg.num_patterns:3d} CG-t={cg.runtime_sec:.3f}s"
            )

    csv_path = out_dir / "scalability_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Plot 2 (Required): Runtime of both methods against n (log scale)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=200)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AOS5 Part B required experiments.")
    parser.add_argument("--time-limit", type=float, default=600.0, help="Solver time limit per run in seconds (10 min).")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    fig_dir = Path(__file__).resolve().parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    run_part1_experiments(out_dir, fig_dir)
    run_part2_scalability(out_dir, fig_dir, time_limit=args.time_limit)
    print(f"\nDone. Clean CSV results saved to {out_dir} and plots saved to {fig_dir}.")


if __name__ == "__main__":
    main()
