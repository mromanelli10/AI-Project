import numpy as np
import pandas as pd
from scipy.optimize import linprog

# ------------------------------------------------------------
# 1. Data
# ------------------------------------------------------------
NAMES = ["Solar", "Wind", "Gas", "Coal", "Hydro"]

C = np.array([66, 72, 145, 233, 62], dtype=float)
EF = np.array([0.047512, 0.012297, 0.484170, 0.911888, 0.023762])
R = np.array([0.06, 0.08, 0.04, 0.10, 0.02])
PWR = np.array([41190, 13570, 58560, 5190, 19350], dtype=float)
AFACT = np.array([0.15, 0.25, 0.80, 0.80, 0.35])

UB = PWR * AFACT
REQ = 27064.155251

# rows: cost, emissions, risk
F = np.vstack([C, EF, R])

Aeq = np.ones((1, 5))
beq = np.array([REQ])
bounds = [(0.0, UB[i]) for i in range(5)]


def solve_lp(w, scale):
    """Minimizes the weighted normalized sum for the LP."""
    f = F.T @ (w / scale)
    res = linprog(
        f,
        A_eq=Aeq,
        b_eq=beq,
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


# ------------------------------------------------------------
# 2. Ideal, nadir, and normalization
# ------------------------------------------------------------
Zpayoff = np.zeros((3, 3))

for k in range(3):
    w = np.zeros(3)
    w[k] = 1.0
    x = solve_lp(w, np.ones(3))
    Zpayoff[k] = F @ x

ideal = np.diag(Zpayoff)
nadir = Zpayoff.max(axis=0)
scale = nadir - ideal

if not np.all(scale > 0):
    raise ValueError("Some normalization range is zero.")

print("Payoff table:")
print(pd.DataFrame(
    Zpayoff,
    index=["min_TC", "min_TE", "min_TR"],
    columns=["Cost_EUR", "Emissions_t", "RiskProxy_MWh"],
))

print("\nIdeal / nadir / scale:")
print(pd.DataFrame(
    np.column_stack([ideal, nadir, scale]),
    index=["Cost", "Emissions", "Risk"],
    columns=["Ideal", "Nadir", "Scale"],
))


# ------------------------------------------------------------
# 3. Weighted-sum grid
# ------------------------------------------------------------
N = 40
W = []

for ic in range(N + 1):
    for ie in range(N - ic + 1):
        W.append([ic, ie, N - ic - ie])

W = np.array(W, dtype=float) / N

X = np.zeros((len(W), 5))

for j, w in enumerate(W):
    X[j] = solve_lp(w, scale)

Z = X @ F.T

# remove duplicate dispatches
_, ia = np.unique(np.round(X, 4), axis=0, return_index=True)
Xu = X[ia]
Zu = Z[ia]

print(f"\nNumber of weight combinations: {len(W)}")
print(f"Number of unique dispatches: {len(ia)}")


# ------------------------------------------------------------
# 4. Reference configurations A, B, C
# ------------------------------------------------------------
XA = np.array([
    UB[0],
    UB[1],
    REQ - UB[0] - UB[1] - UB[4],
    0.0,
    UB[4],
])

XB = np.array([
    UB[0],
    0.0,
    REQ - UB[0] - UB[4],
    0.0,
    UB[4],
])

XC = np.array([
    0.0,
    0.0,
    REQ - UB[4],
    0.0,
    UB[4],
])

Xanchor = np.vstack([XA, XB, XC])
Zanchor = Xanchor @ F.T

print("\nReference configurations A, B, C:")
print(pd.DataFrame(
    np.column_stack([Xanchor, Zanchor]),
    index=["A", "B", "C"],
    columns=[
        "Solar", "Wind", "Gas", "Coal", "Hydro",
        "Cost_EUR", "Emissions_t", "RiskProxy_MWh",
    ],
))


# ------------------------------------------------------------
# 5. Verify supporting weights for segments A-B and B-C
# ------------------------------------------------------------
wE = 0.10
edgeWeights = np.zeros((2, 3))
pairs = [(0, 1), (1, 2)]

for e, (p, q) in enumerate(pairs):
    d = (Zanchor[q] - Zanchor[p]) / scale

    # wc*dC + we*dE + wr*dR = 0
    # wc + wr = 1 - we
    A = np.array([
        [d[0], d[2]],
        [1.0, 1.0],
    ])
    rhs = np.array([-wE * d[1], 1.0 - wE])

    v = np.linalg.solve(A, rhs)
    w = np.array([v[0], wE, v[1]])

    if not np.all(w > 0):
        raise ValueError("No positive supporting weights found.")

    f = F.T @ (w / scale)
    res = linprog(
        f,
        A_eq=Aeq,
        b_eq=beq,
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        raise RuntimeError(res.message)

    best_value = f @ res.x
    endpoint_values = Xanchor[[p, q]] @ f

    if np.max(np.abs(endpoint_values - best_value)) >= 1e-7:
        raise ValueError("Segment is not globally supported.")

    edgeWeights[e] = w

print("\nVerified supporting weights:")
print(pd.DataFrame(
    edgeWeights,
    index=["Segment_AB", "Segment_BC"],
    columns=["wc", "we", "wr"],
))


# ------------------------------------------------------------
# 6. Sampling the supported segments
# ------------------------------------------------------------
lam = np.linspace(0.0, 1.0, 101)

XAB = (1.0 - lam)[:, None] * XA + lam[:, None] * XB
XBC = (1.0 - lam)[:, None] * XB + lam[:, None] * XC

Xsegments = np.vstack([XAB, XBC[1:]])
Zsegments = Xsegments @ F.T

if np.max(np.abs(Xsegments.sum(axis=1) - REQ)) >= 1e-7:
    raise ValueError("Generation balance violated.")

if np.any(Xsegments < -1e-7):
    raise ValueError("Negative generation.")

if np.any(Xsegments > UB + 1e-7):
    raise ValueError("Capacity exceeded.")
