AI written
# Known Limitations

## Dimension-Adaptive Sparse Grid Blind Spot on Pure Higher-Order Interactions

`energyuq` uses EasyVVUQ's dimension-adaptive Stochastic Collocation (`SCSampler` with `sparse=True, midpoint_level1=True, dimension_adaptive=True` and `SCAnalysis.adapt_dimension(..., method="var")`).

### Problem
When a system exhibits a **pure 3-way (or higher-order) interaction** without significant lower-order 2-way projections across all pairs of the involved variables, the adaptive sampler can miss the interaction and declare convergence prematurely—even with very tight tolerances (`mean_tol=1e-6`, `var_tol=1e-6`).

### Why It Happens
1. **Admissibility constraint**: In Smolyak sparse grids, a 3-way multi-index such as `(2, 2, 1, 1, 2, 1)` only becomes admissible after **all** of its lower-order 2-way faces—`(2, 2, 1, 1, 1, 1)`, `(2, 1, 1, 1, 2, 1)`, and `(1, 2, 1, 1, 2, 1)`—are already in `l_norm`.
2. **Zero 2D midpoint projection**: A pure interaction term (e.g., $z_a z_b z_c$ centered at the midpoint $z_i = 0$) evaluates to `0` on every 2D slice where any one of the three variables is held at its midpoint.
3. **Early convergence**: `adapt_dimension(..., method="var")` observes zero variance gain on the missing 2-way faces, so it never promotes them. Instead, it refines other terms until relative variance changes drop below tolerance and `refine_and_analyse` stops.

### Reproduction
```bash
PYTHONPATH=. .venv/bin/python -m validation.validate three_way
```
In validation (`three_way`), `refine_and_analyse` converges without adding `(2, 2, 1, 1, 2, 1)`, resulting in `S3 = 0.0` (expected `0.07056`) and a ~21.6% variance underestimate.
