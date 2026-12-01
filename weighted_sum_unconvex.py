import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

# ------------------------------------------------------------
# 1. Data
# ------------------------------------------------------------
NAMES = ["Solar", "Wind", "Gas", "Coal", "Hydro"]

C = np.array([66, 72, 145, 233, 62], dtype=float)
EF = np.array([0.047512, 0.012297, 0.484170, 0.911888, 0.023762])
R = np.array([0.06, 0.08, 0.04, 0.10, 0.02])
PWR = np.array([41190, 13570, 58560, 5190, 19350], dtype=float)
AFACT = np.array([0.15, 0.25, 0.80, 0.80, 0.35])
PMIN = np.array([0, 0, 15000, 1500, 0], dtype=float)

UB = PWR * AFACT
REQ = 27064.15525

# rows: cost, emissions, risk
F = np.vstack([C, EF, R])

n = len(NAMES)


def solve_milp(w, scale):
    """
    z = [X(5), Y(5)]
    Y is binary, X is continuous.
    """
    fX = F.T @ (w / scale)
    c = np.concatenate([fX, np.zeros(n)])

    # Balance: sum(X) = REQ
    Aeq = np.zeros((1, 2 * n))
    Aeq[0, :n] = 1.0
    eq = LinearConstraint(Aeq, REQ, REQ)

    # X_i - UB_i*Y_i <= 0
    # -X_i + PMIN_i*Y_i <= 0
    Aineq = np.zeros((2 * n, 2 * n))

    for i in range(n):
        Aineq[i, i] = 1.0
        Aineq[i, n + i] = -UB[i]

        Aineq[n + i, i] = -1.0
        Aineq[n + i, n + i] = PMIN[i]

    ineq = LinearConstraint(Aineq, -np.inf, 0.0)

    lb = np.concatenate([np.zeros(n), np.zeros(n)])
    ub = np.concatenate([UB, np.ones(n)])
    bounds = Bounds(lb, ub)

    integrality = np.concatenate([np.zeros(n), np.ones(n)])

    res = milp(
        c=c,
        constraints=[eq, ineq],
        integrality=integrality,
        bounds=bounds,
        options={"disp": False},
    )

    if not res.success:
        raise RuntimeError(res.message)

    z = res.x
    X = z[:n]
    Y = np.round(z[n:])
    return X, Y


# ------------------------------------------------------------
# 2. Ideal, nadir, and normalization
# ------------------------------------------------------------
Zpayoff = np.zeros((3, 3))

for k in range(3):
    w = np.zeros(3)
    w[k] = 1.0
    X, Y = solve_milp(w, np.ones(3))
    Zpayoff[k] = F @ X

ideal = np.diag(Zpayoff)
nadir = Zpayoff.max(axis=0)
scale = nadir - ideal

if not np.all(scale > 0):
    raise ValueError("Some normalization range is zero.")

print("MILP payoff table:")
print(pd.DataFrame(
    Zpayoff,
    index=["min_TC", "min_TE", "min_TR"],
    columns=["Cost_EUR", "Emissions_t", "RiskProxy_MWh"],
))

print("\nMILP ideal / nadir / scale:")
print(pd.DataFrame(
    np.column_stack([ideal, nadir, scale]),
    index=["Cost", "Emissions", "Risk"],
    columns=["Ideal", "Nadir", "Scale"],
))


# ------------------------------------------------------------
# 3. Weight grid
# ------------------------------------------------------------
N = 40
W = []

for ic in range(N + 1):
    for ie in range(N - ic + 1):
        W.append([ic, ie, N - ic - ie])

W = np.array(W, dtype=float) / N

# Ten combinations from the LINGO experiments
W10 = np.array([
    [1.00, 0.00, 0.00],
    [0.00, 1.00, 0.00],
    [0.00, 0.00, 1.00],
    [0.50, 0.50, 0.00],
    [0.50, 0.00, 0.50],
    [0.00, 0.50, 0.50],
    [0.33, 0.33, 0.34],
    [0.10, 0.10, 0.80],
    [0.80, 0.10, 0.10],
    [0.10, 0.80, 0.10],
])

W = np.unique(np.vstack([W, W10]), axis=0)

Xall = np.zeros((len(W), n))
Yall = np.zeros((len(W), n))

for j, w in enumerate(W):
    X, Y = solve_milp(w, scale)
    Xall[j] = X
    Yall[j] = Y

Zall = Xall @ F.T

print(f"\nNumber of weight combinations: {len(W)}")


# ------------------------------------------------------------
# 4. Single-objective reference solutions
# ------------------------------------------------------------
Xanchor = np.zeros((3, n))
Yanchor = np.zeros((3, n))

for k in range(3):
    w = np.zeros(3)
    w[k] = 1.0
    X, Y = solve_milp(w, np.ones(3))
    Xanchor[k] = X
    Yanchor[k] = Y

Zanchor = Xanchor @ F.T

print("\nMILP single-objective reference solutions:")
print(pd.DataFrame(
    np.column_stack([Xanchor, Zanchor]),
    index=["M1_MinCost", "M2_MinEmissions", "M3_MinRisk"],
    columns=[
        "Solar", "Wind", "Gas", "Coal", "Hydro",
        "Cost_EUR", "Emissions_t", "RiskProxy_MWh",
    ],
))
