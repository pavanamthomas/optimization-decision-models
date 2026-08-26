# optimization-decision-models

[![CI](https://github.com/pavanamthomas/optimization-decision-models/actions/workflows/ci.yml/badge.svg)](https://github.com/pavanamthomas/optimization-decision-models/actions)

Small programmes I can write down, solve, and then check by substituting the reported point back into the original functions.

Each model is a mathematical programme: a domain, an objective, constraints, a declared method. Parameters in the scripts, tests, and notebook are **illustrative**. They are not estimated from a plant, a market, or a survey. Solver status is not the check; `optmodels.checks` is.

The claim is limited: given the symbols as written, the computed point satisfies the first-order or discrete conditions that the method is designed to enforce, up to documented tolerance. It is not a recommendation for an organisation.

## Reading order

1. `tests/` — feasibility, integrality, closed-form agreement, independent residuals
2. `MODEL_AUDIT_CHECKLIST.md` — questions every model has to answer
3. `docs/model_catalogue.md` — variables, parameters, domain, objective, constraints, method, what the solution licenses

Then `src/optmodels/` and `scripts/run_all.py`. Remaining bounds: `ROADMAP.md` (issues #3 and #4 are closed). Recorded failures: `docs/failures_and_corrections.md`.

## What I am practising

- Turning an allocation or routing story into variables, a feasible set, and an objective
- Distinguishing a convex quadratic with a unique minimizer from multimodal local search
- Reading a Lagrange multiplier or an LP dual as a marginal value *inside the model*
- Checking a solver output by substitution (`optmodels.checks`)
- Enumerating a tiny discrete programme to confirm a Bellman recursion or a 0–1 knapsack
- Separating expected-cost optimality from maximin under scenarios, and SAA from a fixed three-scenario list

## Methods

| Class | Module | Method |
| --- | --- | --- |
| Convex quadratic | `optmodels.unconstrained` | Closed form \(x^\star=-Q^{-1}c\) when \(Q\succ 0\); BFGS for comparison |
| Smooth unconstrained | `optmodels.unconstrained` | Analytic gradient, central-difference check, multi-start local search |
| Cobb–Douglas demand | `optmodels.constrained` | Marshallian closed form; SLSQP on equality and inequality budget sets |
| Linear programme | `optmodels.linear_program` | Primal via `scipy.optimize.linprog`; dual solved independently |
| 0–1 integer | `optmodels.integer_program` | PuLP/CBC; SciPy MILP cross-check; brute-force enumeration on small instances |
| Shortest path | `optmodels.network` | Dijkstra (non-negative lengths; no NetworkX) |
| Transportation | `optmodels.network` | Balanced transportation as an equality-constrained LP |
| Dynamic programme | `optmodels.dynamic_program` | Backward Bellman recursion on a finite grid; brute-force on tiny \(T,W\) |
| Uncertainty | `optmodels.uncertainty` | Scenario expected-cost minimisation versus maximin; one-parameter sensitivity |

`optmodels.checks` does not call a solver. It evaluates objectives, slacks, Marshallian shares, integrality, and finite-difference gradients at a supplied point.

There is no empirical dataset. Coefficients are chosen so that closed forms, duals, or complete enumerations exist.

## Shared assumptions

- The feasible set and the objective are those written in the catalogue.
- Coefficients are known and constant unless a sensitivity sweep is explicit.
- Linear programmes treat activity as divisible; integer programmes do not.
- Dijkstra requires non-negative arc lengths.
- Scenario probabilities in expected-cost problems are part of the model; maximin does not use them.
- Numerical methods stop at finite tolerance. Agreement with a closed form checks the implementation, not the economic story.

Model-specific assumptions: `docs/model_catalogue.md`.

## Layout

| Area | Module | Object |
| --- | --- | --- |
| Unconstrained | `optmodels.unconstrained` | Convex quadratic, Rosenbrock, double-well multi-start |
| Constrained | `optmodels.constrained` | Two-good Cobb–Douglas, budget equality/inequality, binding floors |
| Linear | `optmodels.linear_program` | Resource allocation, primal feasibility, independent dual |
| Integer | `optmodels.integer_program` | Project selection / 0–1 knapsack |
| Network | `optmodels.network` | Dijkstra; transportation LP |
| Dynamic | `optmodels.dynamic_program` | Finite-horizon cake-eating |
| Uncertainty | `optmodels.uncertainty` | Scenario expected cost, maximin, sensitivity |
| Checks | `optmodels.checks` | Independent substitution into f and g |
| Figures | `optmodels.plots` | Contours, budget sets, feasible regions, value functions, sensitivity |

## Install and run

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/run_all.py
python -m pytest -q
```

Dependencies: `numpy`, `scipy`, `matplotlib`, `pulp`, and `pytest`. Integer programmes use PuLP's bundled CBC; the default knapsack is also solved with `scipy.optimize.milp` and checked against enumeration.

`scripts/run_all.py` writes figures under `outputs/figures/` and tables under `outputs/tables/`. Numerical values belong there, not in this file.

Notebook: `notebooks/01_resource_allocation.ipynb`.

CI (`.github/workflows/ci.yml`) on `ubuntu-latest`, Python 3.11: install, `pytest -q`, `python scripts/run_all.py`.

## Tests

- Quadratic minimizer matches \(-Q^{-1}c\) when \(Q\) is positive definite.
- Analytic and central-difference gradients agree on Rosenbrock.
- Multi-start recovers the better critical point of a double well that a poor local start misses.
- Cobb–Douglas numerical demand exhausts the budget and matches Marshallian shares \(x_1=\alpha m/p_1\).
- A binding consumption floor produces a boundary solution with slack-free budget.
- LP primal is feasible; the independently solved dual matches the primal objective in the example.
- Integer solution is binary and feasible; on a small knapsack PuLP, SciPy MILP, and enumeration agree.
- Dijkstra distances match a hand-computed graph with non-negative lengths.
- Transportation plan meets supply and demand and attains the LP objective.
- Cake-eating Bellman value matches brute-force enumeration on a tiny state space.
- `checks.py` recomputes objective and constraint residuals without trusting solver status strings.

## Limits

- Illustrative coefficients are not a production plan, a capital budget, or an estimated demand system.
- Local search can stop at a local minimizer; multi-start is a heuristic, not a global certificate, except on the tiny enumerated instances.
- Shadow prices are derivatives of the *modelled* optimal value, valid while the active set stays the same.
- Dijkstra is not a method for negative lengths; transportation here is uncapacitated and balanced.
- Finite-grid DP approximates a continuous state; the brute-force check is on the same grid.
- Expected-cost optimality is not maximin optimality. Neither is a forecast of demand.
- A correct solution of a wrong programme is still a wrong recommendation.

## Author

Dr. Pavanam Thomas  
GitHub: [pavanamthomas](https://github.com/pavanamthomas)  
Email: thomaspavanam@gmail.com

See `CITATION.cff`. MIT License; copyright 2026 Dr. Pavanam Thomas, `LICENSE`.
