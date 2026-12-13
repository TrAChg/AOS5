"""AOS5 Part B: Cutting Stock Problem — Gilmore-Gomory Column Generation vs. Kantorovich Compact ILP.

Clean, self-contained implementation using SciPy's HiGHS LP/MILP solver and exact
unbounded integer knapsack dynamic programming for the pricing subproblem.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix


@dataclass
class CGIteration:
    iteration: int
    lp_obj: float
    min_reduced_cost: float
    num_patterns: int
    duals: list[float]
    new_pattern: list[int] | None


@dataclass
class CGResult:
    lp_bound: float
    lp_solution: list[float]
    ip_obj: float
    ip_solution: list[int]
    rounded_obj: int
    num_patterns: int
    num_iterations: int
    patterns: list[list[int]]
    iterations: list[CGIteration]
    runtime_sec: float
    lp_time_sec: float
    ip_time_sec: float
    gap_to_lp_pct: float
    optimal_certified: bool


@dataclass
class KantorovichResult:
    num_rolls_upper: int
    num_vars: int
    num_constraints: int
    lp_relaxation: float
    theoretical_lp: float
    best_solution: float | None
    best_lower_bound: float | None
    gap_pct: float | None
    runtime_sec: float
    solved_to_optimality: bool
    status_message: str


def unbounded_knapsack_dp(profits: np.ndarray, weights: list[int], capacity: int) -> tuple[float, list[int]]:
    """Solve max sum_i profits[i] * a_i s.t. sum_i weights[i] * a_i <= capacity, a_i in Z>=0."""
    n = len(weights)
    dp = np.zeros(capacity + 1, dtype=np.float64)
    choice = np.full(capacity + 1, -1, dtype=np.int32)

    for c in range(1, capacity + 1):
        best_val = dp[c - 1]
        best_item = -1
        for i in range(n):
            wi = weights[i]
            if wi <= c:
                cand = dp[c - wi] + profits[i]
                if cand > best_val + 1e-12:
                    best_val = cand
                    best_item = i
        dp[c] = best_val
        choice[c] = best_item

    pattern = [0] * n
    rem = capacity
    while rem > 0:
        idx = int(choice[rem])
        if idx == -1:
            rem -= 1
        else:
            pattern[idx] += 1
            rem -= weights[idx]
    return float(dp[capacity]), pattern


def first_fit_decreasing_rolls(W: int, widths: list[int], demands: list[int]) -> int:
    """Compute a valid upper bound K on the number of rolls via First-Fit Decreasing.
    """
    items: list[int] = []
    for w, d in zip(widths, demands):
        items.extend([w] * d)
    items.sort(reverse=True)

    bins_rem: list[int] = []
    for item_w in items:
        placed = False
        for idx, rem in enumerate(bins_rem):
            if rem >= item_w:
                bins_rem[idx] = rem - item_w
                placed = True
                break
        if not placed:
            bins_rem.append(W - item_w)
    return len(bins_rem)


def solve_column_generation(
    W: int,
    widths: list[int],
    demands: list[int],
    tol: float = 1e-6,
    ip_time_limit: float = 60.0,
) -> CGResult:
    """Run Gilmore-Gomory column generation to LP optimality, then solve restricted IP + rounding.
        lp_res.x : vector((λ₁, …, λ_{|𝒫'|)
        lp_res.fun: objective function
        -lp_res.ineqlin.marginals:  π^ = (π₁^, …, πₙ^)*
    """
    t_start = time.perf_counter()
    n = len(widths)
    d_arr = np.asarray(demands, dtype=np.float64)

    patterns: list[list[int]] = [
        [(W // widths[i]) if j == i else 0 for j in range(n)] for i in range(n)
    ]
    history: list[CGIteration] = []

    it = 0
    lp_res = None
    while True:
        it += 1
        A = np.asarray(patterns, dtype=np.float64).T
        c = np.ones(len(patterns), dtype=np.float64)
        lp_res = linprog(c, A_ub=-A, b_ub=-d_arr, bounds=(0.0, None), method="highs")
        if not lp_res.success:
            raise RuntimeError(f"RMP LP failed at iteration {it}: {lp_res.message}")

        duals = np.maximum(0.0, -lp_res.ineqlin.marginals)
        knap_val, new_pat = unbounded_knapsack_dp(duals, widths, W)
        reduced_cost = 1.0 - knap_val

        if reduced_cost < -tol:
            history.append(
                CGIteration(
                    iteration=it,
                    lp_obj=float(lp_res.fun),
                    min_reduced_cost=float(reduced_cost),
                    num_patterns=len(patterns),
                    duals=[float(x) for x in duals],
                    new_pattern=new_pat,
                )
            )
            patterns.append(new_pat)
        else:
            history.append(
                CGIteration(
                    iteration=it,
                    lp_obj=float(lp_res.fun),
                    min_reduced_cost=float(reduced_cost),
                    num_patterns=len(patterns),
                    duals=[float(x) for x in duals],
                    new_pattern=None,
                )
            )
            break

    t_lp_end = time.perf_counter()

    assert lp_res is not None
    lp_bound = float(lp_res.fun)
    lp_sol = [float(x) for x in lp_res.x]
    rounded_obj = int(np.sum(np.ceil(np.maximum(0.0, lp_res.x) - 1e-9)))

    A_final = np.asarray(patterns, dtype=np.float64).T
    c_final = np.ones(len(patterns), dtype=np.float64)
    ip_res = milp(
        c=c_final,
        integrality=np.ones(len(patterns), dtype=np.int8),
        bounds=Bounds(0.0, np.inf),
        constraints=LinearConstraint(A_final, lb=d_arr, ub=np.inf),
        options={"time_limit": ip_time_limit},
    )
    t_end = time.perf_counter()

    if ip_res.x is not None:
        ip_sol = [int(round(v)) for v in ip_res.x]
        ip_obj = float(sum(ip_sol))
    else:
        ip_sol = [int(np.ceil(max(0.0, v) - 1e-9)) for v in lp_res.x]
        ip_obj = float(rounded_obj)

    ceil_lp = float(np.ceil(lp_bound - 1e-9))
    gap_pct = ((ip_obj - lp_bound) / lp_bound) * 100.0 if lp_bound > 0 else 0.0

    return CGResult(
        lp_bound=lp_bound,
        lp_solution=lp_sol,
        ip_obj=ip_obj,
        ip_solution=ip_sol,
        rounded_obj=rounded_obj,
        num_patterns=len(patterns),
        num_iterations=it,
        patterns=patterns,
        iterations=history,
        runtime_sec=t_end - t_start,
        lp_time_sec=t_lp_end - t_start,
        ip_time_sec=t_end - t_lp_end,
        gap_to_lp_pct=gap_pct,
        optimal_certified=abs(ip_obj - ceil_lp) < 1e-6,
    )


def solve_kantorovich_compact(
    W: int,
    widths: list[int],
    demands: list[int],
    time_limit: float = 60.0,
    K: int | None = None,
) -> KantorovichResult:
    """Solve Kantorovich's compact ILP formulation (and its LP relaxation) using HiGHS."""
    n = len(widths)
    if K is None:
        K = first_fit_decreasing_rolls(W, widths, demands)

    # Variable layout:
    #   y_0 .. y_{K-1}              (indices 0 .. K-1)
    #   z_{i,k} for k in 0..K-1, i in 0..n-1  (index K + k*n + i)
    num_vars = K * (n + 1)
    num_constraints = n + K

    c = np.zeros(num_vars, dtype=np.float64)
    c[:K] = 1.0

    # Sparse matrix A:
    # Rows 0..n-1:     sum_k z_{i,k} >= d_i        (demand)
    # Rows n..n+K-1:   sum_i w_i z_{i,k} - W y_k <= 0  (roll capacity)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for k in range(K):
        # Capacity row n + k: -W * y_k + sum_i w_i * z_{i,k} <= 0
        cap_row = n + k
        rows.append(cap_row)
        cols.append(k)
        vals.append(-float(W))
        for i in range(n):
            z_col = K + k * n + i
            rows.append(i)
            cols.append(z_col)
            vals.append(1.0)

            rows.append(cap_row)
            cols.append(z_col)
            vals.append(float(widths[i]))

    A_csc = csc_matrix((vals, (rows, cols)), shape=(num_constraints, num_vars))
    lb = np.concatenate([np.asarray(demands, dtype=np.float64), np.full(K, -np.inf)])
    ub = np.concatenate([np.full(n, np.inf), np.zeros(K, dtype=np.float64)])

    var_ub = np.empty(num_vars, dtype=np.float64)
    var_ub[:K] = 1.0
    for k in range(K):
        for i in range(n):
            var_ub[K + k * n + i] = float(min(demands[i], W // widths[i]))

    theoretical_lp = sum(w * d for w, d in zip(widths, demands)) / float(W)

    # Solve LP relaxation explicitly
    A_ub_lp = csc_matrix(
        (
            [-v if r < n else v for r, v in zip(rows, vals)],
            (rows, cols),
        ),
        shape=(num_constraints, num_vars),
    )
    b_ub_lp = np.concatenate([-np.asarray(demands, dtype=np.float64), np.zeros(K, dtype=np.float64)])
    lp_res = linprog(c, A_ub=A_ub_lp, b_ub=b_ub_lp, bounds=list(zip(np.zeros(num_vars), var_ub)), method="highs")
    lp_relax = float(lp_res.fun) if lp_res.success else theoretical_lp

    # Solve MIP with time limit
    t0 = time.perf_counter()
    mip_res = milp(
        c=c,
        integrality=np.ones(num_vars, dtype=np.int8),
        bounds=Bounds(0.0, var_ub),
        constraints=LinearConstraint(A_csc, lb=lb, ub=ub),
        options={"time_limit": time_limit},
    )
    runtime = time.perf_counter() - t0

    best_sol = float(mip_res.fun) if mip_res.fun is not None else None
    best_lb = float(mip_res.mip_dual_bound) if getattr(mip_res, "mip_dual_bound", None) is not None else None
    gap_pct = float(mip_res.mip_gap) * 100.0 if getattr(mip_res, "mip_gap", None) is not None else None
    solved_opt = bool(mip_res.success and mip_res.status == 0)

    return KantorovichResult(
        num_rolls_upper=K,
        num_vars=num_vars,
        num_constraints=num_constraints,
        lp_relaxation=lp_relax,
        theoretical_lp=theoretical_lp,
        best_solution=best_sol,
        best_lower_bound=best_lb,
        gap_pct=gap_pct,
        runtime_sec=runtime,
        solved_to_optimality=solved_opt,
        status_message=str(mip_res.message),
    )


def generate_random_instance(
    n: int,
    W: int = 1000,
    w_min: int = 100,
    w_max: int = 500,
    d_min: int = 1,
    d_max: int = 50,
    seed: int = 42,
) -> tuple[int, list[int], list[int]]:
    """Generate a reproducible random cutting stock instance per AOS5 Part B specification."""
    rng = np.random.default_rng(seed)
    widths = sorted([int(x) for x in rng.integers(w_min, w_max + 1, size=n)], reverse=True)
    demands = [int(x) for x in rng.integers(d_min, d_max + 1, size=n)]
    return W, widths, demands
