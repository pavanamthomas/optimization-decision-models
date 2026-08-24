# How this lab records work

Optimisation claims here separate solver success from a proved optimum. Write the programme (objective, constraints, convexity), the KKT or dual object you expect, and the failure mode (local min, infeasibility, solver success without stationarity) before changing code.

If the claim is numerical, add a test that would fail if a solver return code were treated as a proof. CI on `main` means pytest still passes. It is not a production scheduling system.

Issues are the public queue. `ROADMAP.md` is the bound. A green badge is not a correction.
