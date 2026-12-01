# Multi-Objective Optimization of the Italian Power Grid

**Optimal power grid allocation and energy dispatch: a multi-criteria analysis of the 2025 Italian energy scenario.**

Course project for *Artificial Intelligence and Decision Making*, University of Bologna (A.Y. 2026/2027).
Authors: Ettore D'Anna, Eva Foglová, Michela Romanelli.

## Overview

This project models the Italian day-ahead electricity dispatch as a three-objective optimization problem: minimize **cost**, **CO2 emissions**, and **unserved-energy risk** while meeting a fixed hourly demand. We solve the problem both as a continuous linear program (LP) and as a mixed-integer linear program (MILP) with minimum stable generation, then compare three solution strategies:

1. **Weighted-sum scalarization** over a simplex grid of weights.
2. **Epsilon-constraint method** with auxiliary feasibility bounds and dominance filtering.
3. **Two-stage minimax-regret robustness analysis** across stress scenarios.

The central finding: weighted-sum reliably finds only the extreme anchor dispatches, while the epsilon-constraint method recovers the interior of the Pareto frontier, and the interior schedule P4 is the most resilient under uncertainty.

## Model

Five generation technologies are dispatched to meet demand `REQ = 27,064.155251 MWh`:

| Technology | Cost (EUR/MWh) | Emission factor (t/MWh) | Risk | Available capacity (MWh) | Min output (MWh) |
|---|---|---|---|---|---|
| Solar | 66 | 0.047512 | 0.06 | 6,178.5 | 0 |
| Wind | 72 | 0.012297 | 0.08 | 3,392.5 | 0 |
| Gas | 145 | 0.484170 | 0.04 | 46,848.0 | 15,000 |
| Coal | 233 | 0.911888 | 0.10 | 4,152.0 | 1,500 |
| Hydro | 62 | 0.023762 | 0.02 | 6,772.5 | 0 |

Objectives:

- Cost: `f1(x) = sum(CUNIT_i * x_i)`
- Emissions: `f2(x) = sum(EF_i * x_i)`
- Risk: `f3(x) = sum(RISK_i * x_i)`

Constraints: demand balance `sum(x_i) = REQ`, and availability bounds `0 <= x_i <= UB_i * AFACT_i`. In the MILP, binary commitment variables add `PMIN_i * y_i <= x_i <= PMAX_i * y_i`, which makes the feasible set non-convex.

Costs are LCOE-based (IRENA, JRC, Irex); emission factors follow ISPRA/IPCC; risk coefficients come from ENTSO-E adequacy metrics and Terna forced-outage rates.

## Repository Contents

| File | Description |
|---|---|
| `weighted_sum_convex.py` | Continuous LP: payoff table, normalization, 861-point weight grid, unique dispatches A/B/C, and verification of the supported efficient segments. |
| `weighted_sum_unconvex.py` | MILP weight sweep with binary commitment and minimum generation; returns the M1/M2/M3 anchors and the sampled frontier. |
| `non_convex_epsilon_method.py` | Epsilon-constraint MILP at fixed `epsE = 8000` t and `epsR = 1038.06` MWh, minimizing total cost. |
| `data.xlsx` | Input data for the 2025 Italian scenario. |
| `AI_project_report.pdf` | Full 35-page project report with derivations, figures, and discussion. |

## Methods and Results

### Weighted Sum (Chapter 2)

The LP variant builds the payoff table, derives ideal/nadir scaling, and sweeps 861 weight vectors on a 40-step simplex. Only three distinct dispatches appear (A, B, C), because cost and emissions are not in conflict for this data (gas is worse than renewables on both criteria). The script verifies that the segments A-B and B-C are globally supported by strictly positive weight vectors.

At baseline demand the MILP returns three anchors:

| Point | Cost (EUR) | Emissions (t) | Risk (MWh) |
|---|---|---|---|
| M1 (min cost) | 2.9441e6 | 7,674.9 | 1,052.9 |
| M2 (min emissions) | 2.9645e6 | 7,555.4 | 1,120.8 |
| M3 (min risk) | 3.3622e6 | 9,985.5 | 947.12 |

A reduced-demand scenario (`REQ = 20,000 MWh`) exposes an **unsupported efficient dispatch** Q, which weighted sum cannot recover because the segment between the gas-off and gas-on solutions crosses the forbidden gas band (0 < x_Gas < 15,000).

### Epsilon-Constraint Method (Chapter 3)

Cost is minimized subject to emission and risk caps, with auxiliary optimization to keep the epsilon pairs feasible. This yields six Pareto candidates:

| Candidate | Cost (EUR) | Emissions (t) | Risk (MWh) |
|---|---|---|---|
| P1 | 2,944,144 | 7,674.90 | 1,052.95 |
| P2 | 2,956,144 | 7,604.47 | 1,092.95 |
| P3 | 2,964,500 | 7,555.43 | 1,120.80 |
| P4 | 2,999,444 | 7,980.56 | 1,038.95 |
| P5 | 3,181,144 | 8,984.87 | 992.95 |
| P6 | 3,362,186 | 9,985.54 | 947.12 |

The frontier splits into two regimes: a **renewable-substitution** branch (P1 to P3, wind replacing solar with gas held at minimum) and a **thermal-backstop** branch (P3 to P6, gas ramping up to displace wind and then solar). Enumeration of 14 physically feasible unit-commitment states confirms that only the states matching P1 and P6 are optimal without fixing the binary vector.

### Robustness and Minimax Regret (Chapter 4)

The six candidates are stress-tested in four scenarios: nominal, TTF gas shock (gas price 145 to 250 EUR/MWh), Dunkelflaute (solar and wind availability cut by ~67%), and hydro drought (hydro availability 0.35 to 0.15). Realized performance includes forced curtailment, gas upward reserve, and a 40 EUR/MWh balancing premium.

Normalized worst-case regret ranks the candidates as follows:

| Candidate | Worst-case regret |
|---|---|
| P4 | **0.746** |
| P1 | 0.862 |
| P5 | 0.963 |
| P2 | 1.000 |
| P3 | 1.000 |
| P6 | 1.219 |

**Recommendation:** P4 (solar 4,591.66, gas 15,700, hydro 6,772.5 MWh) minimizes worst-case regret. It keeps a 700 MWh thermal buffer above the gas minimum while retaining most of the cheap solar share, hedging against both fuel shocks and renewable shortfalls. All weighted-sum vertices are dominated in regret terms.

## Getting Started

### Requirements

- Python 3.9+
- `numpy`, `scipy`, `pandas`

Install with:

```
pip install numpy scipy pandas
```

### Running

Each script is standalone and prints its results to the console.

```
python weighted_sum_convex.py       # LP payoff table, weight sweep, supported segments
python weighted_sum_unconvex.py     # MILP payoff table and anchor dispatches
python non_convex_epsilon_method.py # single epsilon-constraint solve
```

To explore other epsilon pairs, edit `eps_e` and `eps_r` at the top of `non_convex_epsilon_method.py`. Keep in mind that the two bounds are interdependent: for a given emission cap, risk cannot be set below the minimum achievable value, or the problem becomes infeasible.

## Author Contributions

- **D'Anna** — epsilon-constraint method.
- **Foglová** — weighted-sum method.
- **Romanelli** — model, data, and robustness analysis.
