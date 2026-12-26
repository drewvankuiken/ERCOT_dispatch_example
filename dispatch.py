"""Single-hour DC dispatch, excerpted from the research solver."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class CostSegment:
    """A single segment of a piecewise-linear cost curve."""
    q_min: float    # MW, cumulative lower bound
    q_max: float    # MW, cumulative upper bound
    mc: float       # $/MWh marginal cost for this segment


@dataclass
class DispatchResult:
    """Result of a single-period dispatch."""
    q: np.ndarray              # (n_nodes,) generation by county
    lam: float                 # economic system marginal price
    mu: np.ndarray             # (n_corridors,) corridor shadow prices (max of +/- direction)
    mu_pos: np.ndarray         # (n_corridors,) positive direction shadow prices
    mu_neg: np.ndarray         # (n_corridors,) negative direction shadow prices
    lmp: np.ndarray            # (n_nodes,) locational marginal prices
    total_cost: float          # objective value
    status: str                # solver status
    flows: np.ndarray          # (n_corridors,) power flows on corridors
    shed: np.ndarray | None = None  # (n_nodes,) load shedding, if modeled


def _nan_result(n: int, n_corr: int, status: str) -> DispatchResult:
    return DispatchResult(
        q=np.full(n, np.nan),
        lam=np.nan,
        mu=np.full(n_corr, np.nan),
        mu_pos=np.full(n_corr, np.nan),
        mu_neg=np.full(n_corr, np.nan),
        lmp=np.full(n, np.nan),
        total_cost=np.nan,
        status=status,
        flows=np.full(n_corr, np.nan),
        shed=np.full(n, np.nan),
    )


def _solve_with_highs_retry(
    c: np.ndarray,
    A_ub: np.ndarray,
    b_ub: np.ndarray,
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    bounds: list[tuple[float, float]],
):
    """Solve with HiGHS, retrying ambiguous primal-feasible statuses for duals.

    The dynamic-entry dispatch needs valid LP duals to construct LMPs.  Some
    degenerate profiles return HiGHS' ``Unknown; primal_status is Feasible``
    through SciPy's default selector: the primal vector exists but its duals
    must not be treated as prices.  Retry only that ambiguous case with the
    dual simplex method and presolve disabled; accept it only if HiGHS then
    reports a fully optimal solution.
    """
    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    if result.success or "primal_status is Feasible" not in str(result.message):
        return result

    retry = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs-ds",
        options={"presolve": False},
    )
    if retry.success:
        return retry
    return result


def dispatch_lp(
    D: np.ndarray,
    segments: list[list[CostSegment]],
    PTDF: np.ndarray,
    k: np.ndarray,
    k_neg: np.ndarray | None = None,
    fixed_injection: np.ndarray | None = None,
) -> DispatchResult:
    """Solve dispatch with piecewise-linear cost curves (LP formulation).

    Each node r has segments s with (q_min_s, q_max_s, mc_s).
    Decision variables: g_{r,s} = generation from segment s of node r.
    q_r = sum_s g_{r,s}.

    Parameters
    ----------
    D : (n_nodes,) demand vector
    segments : list of CostSegment lists per node
    PTDF : (n_corridors, n_nodes) PTDF matrix
    k : (n_corridors,) corridor capacity limits (MW)
    """
    n = len(D)
    n_corr = PTDF.shape[0]
    VOLL = 10000.0
    I = np.zeros(n, dtype=float) if fixed_injection is None else np.asarray(fixed_injection, dtype=float).clip(min=0.0)
    k_pos = np.asarray(k, dtype=float)
    k_neg_vec = k_pos if k_neg is None else np.asarray(k_neg, dtype=float)

    # Flatten segments into a single variable vector.
    seg_info = []  # (node_idx, seg_width, seg_mc)
    for r in range(n):
        for seg in segments[r]:
            width = seg.q_max - seg.q_min
            if width > 0:
                seg_info.append((r, width, seg.mc))

    n_seg = len(seg_info)
    if n_seg == 0:
        return DispatchResult(
            q=np.zeros(n), lam=np.nan, mu=np.full(n_corr, np.nan),
            mu_pos=np.full(n_corr, np.nan), mu_neg=np.full(n_corr, np.nan),
            lmp=np.full(n, np.nan), total_cost=np.nan, status="infeasible",
            flows=np.full(n_corr, np.nan),
        )

    mc_vec = np.array([s[2] for s in seg_info])
    width_vec = np.array([s[1] for s in seg_info])

    # Node-segment mapping matrix: A[r, s] = 1 if segment s belongs to node r.
    A = np.zeros((n, n_seg))
    for s_idx, (r, _, _) in enumerate(seg_info):
        A[r, s_idx] = 1.0

    # Decision variables: x = [g (n_seg), shed (n)]
    c = np.concatenate([mc_vec, np.full(n, VOLL)])

    # Power balance: ones' @ A @ g + ones' @ shed = sum(D)
    # Since each segment belongs to exactly one node, ones' @ A = ones(n_seg)
    A_eq = np.concatenate([np.ones(n_seg), np.ones(n)]).reshape(1, -1)
    b_eq = np.array([np.sum(D - I)])

    # Corridor constraints:
    #   PTDF @ (A @ g + I - D + shed) <= k  →  [PTDF @ A | PTDF] x <= k + PTDF @ (D - I)
    ptdf_A = PTDF @ A
    ptdf_D = PTDF @ (D - I)
    A_ub = np.vstack([
        np.hstack([ptdf_A, PTDF]),
        np.hstack([-ptdf_A, -PTDF]),
    ])
    b_ub = np.concatenate([k_pos + ptdf_D, k_neg_vec - ptdf_D])

    bounds = [(0.0, float(w)) for w in width_vec] + [(0.0, float(d)) for d in D]

    res = _solve_with_highs_retry(c, A_ub, b_ub, A_eq, b_eq, bounds)

    if not res.success:
        return _nan_result(n, n_corr, res.message)

    g_val = res.x[:n_seg]
    q_val = A @ g_val
    shed_val = res.x[n_seg:]

    lam_econ = float(res.eqlin.marginals[0])
    mu_pos_val = np.asarray(-res.ineqlin.marginals[:n_corr])
    mu_neg_val = np.asarray(-res.ineqlin.marginals[n_corr:2 * n_corr])

    lmp_val = lam_econ * np.ones(n) - PTDF.T @ mu_pos_val + PTDF.T @ mu_neg_val
    flows = PTDF @ (q_val + I - (D - shed_val))
    mu_combined = np.maximum(mu_pos_val, mu_neg_val)

    return DispatchResult(
        q=q_val,
        lam=lam_econ,
        mu=mu_combined,
        mu_pos=mu_pos_val,
        mu_neg=mu_neg_val,
        lmp=lmp_val,
        total_cost=float(res.fun),
        status="optimal",
        flows=flows,
        shed=shed_val,
    )
