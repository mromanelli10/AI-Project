mport numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

# 1. INSIEMI E DATI (DATA)
plants = ["SOLAR", "WIND", "GAS", "COAL", "HYDRO"]
n = len(plants)

pwr   = np.array([41190, 13570, 58560, 5190, 19350], dtype=float)
ef    = np.array([0.047512, 0.012297, 0.484170, 0.911888, 0.023762], dtype=float)
cunit = np.array([66, 72, 145, 233, 62], dtype=float)
afact = np.array([0.15, 0.25, 0.80, 0.80, 0.35], dtype=float)
risk  = np.array([0.06, 0.08, 0.04, 0.10, 0.02], dtype=float)
pmin  = np.array([0, 0, 15000, 1500, 0], dtype=float)

req   = 27064.155251
eps_e = 8000.0
eps_r = 1038.060

# 2. VARIABILI DECISIONALI: [X_0..X_4, Y_0..Y_4]
# Funzione obiettivo: MIN = TC (costo solo sulle X, 0 sulle binarie Y)
c = np.concatenate([cunit, np.zeros(n)])

# Tipo variabili: 0 = continue (X), 1 = intere/binarie (Y)
integrality = np.concatenate([np.zeros(n), np.ones(n)])

# Limiti variabili: X >= 0, 0 <= Y <= 1
lb = np.zeros(2 * n)
ub = np.concatenate([np.full(n, np.inf), np.ones(n)])
bounds = Bounds(lb, ub)

# 3. VINCOLI LINEARI (b_l <= A @ x <= b_u)
# a) Soddisfacimento domanda: SUM(X) == REQ
A_demand = np.hstack([np.ones((1, n)), np.zeros((1, n))])

# b) Limite massimo: X_i - (PWR_i * AFACT_i) * Y_i <= 0
A_max = np.hstack([np.eye(n), -np.diag(pwr * afact)])

# c) Limite minimo: X_i - PMIN_i * Y_i >= 0
A_min = np.hstack([np.eye(n), -np.diag(pmin)])

# d) Metodo Epsilon: TE <= EPS_E  e  TR <= EPS_R
A_em   = np.hstack([ef.reshape(1, n), np.zeros((1, n))])
A_risk = np.hstack([risk.reshape(1, n), np.zeros((1, n))])

A = np.vstack([A_demand, A_max, A_min, A_em, A_risk])

b_l = np.concatenate([[req], np.full(n, -np.inf), np.zeros(n), [-np.inf], [-np.inf]])
b_u = np.concatenate([[req], np.zeros(n), np.full(n, np.inf), [eps_e], [eps_r]])

constraints = LinearConstraint(A, b_l, b_u)

# 4. RISOLUZIONE
res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)

# 5. STAMPA RISULTATI
if res.success:
    X_sol = res.x[:n]
    Y_sol = np.round(res.x[n:]).astype(int)
    TC = res.fun
    TE = np.dot(ef, X_sol)
    TR = np.dot(risk, X_sol)

    print("Stato della soluzione: Optimal")
    print(f"Costo Totale Minimo (TC): {TC:,.2f} EUR")
    print(f"Emissioni Totali (TE):    {TE:,.2f} tCO2e (Limite: {eps_e})")
    print(f"Rischio Totale (TR):      {TR:,.2f} MWh (Limite: {eps_r})\n")

    print("Dettaglio produzione per impianto:")
    for i in range(n):
        print(f" - {plants[i]:<6}: Y = {Y_sol[i]} | X = {X_sol[i]:10.2f} MWh")
else:
    print(f"Nessuna soluzione ottima trovata: {res.message}")
