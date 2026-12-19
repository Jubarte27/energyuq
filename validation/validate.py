import argparse
import itertools
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import energyuq
from src.wrappers import base_wrapper

from .analytical import VALIDATION_MODELS, AnalyticalModel
from .mock_computer import (
    MockComputerState,
    MockEnergyReader,
    make_mock_machine,
    make_mock_param_specs,
)
from .program import make_validation_program


def build_model(bounds: dict[str, tuple[int, int]], name: str = "bilinear") -> AnalyticalModel:
    if name not in VALIDATION_MODELS:
        raise ValueError(f"Unknown validation model {name!r}. Available: {', '.join(VALIDATION_MODELS)}")
    return VALIDATION_MODELS[name](bounds)


def run_validation(
    model_name: str = "bilinear",
    tol: float = 1e-3,
    shape_tol: float = 1e-3,
) -> bool:
    state = MockComputerState()
    machine = make_mock_machine()
    param_specs = make_mock_param_specs(state)
    bounds = {name: spec.bounds(machine) for name, spec in param_specs.items() if spec.enabled(machine)}
    model = build_model(bounds, name=model_name)
    program = make_validation_program(state)
    reader = MockEnergyReader(state, model)

    qoi = "energy_uj"
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(base_wrapper, "pick_reader", return_value=reader),
    ):
        root = Path(tmp) / "validation_run"
        campaign, analysis = energyuq.create(
            program,
            machine,
            dir=root.as_posix(),
            qoi=qoi,
            repeats=1,
            param_specs=param_specs,
        )
        energyuq.refine_and_analyse(
            campaign,
            analysis,
            save_dir=root,
            stable_mode="consecutive",
            mean_tol=1e-3,
            var_tol=1e-3,
            patience=2,
            max_number_of_refinements=30,
        )
        results = campaign.get_last_analysis()

        state_files = sorted(root.rglob("mock_state.json"))
        all_mismatches: list[str] = []
        for sf in state_files:
            all_mismatches.extend(MockComputerState.load(sf).mismatches)
        run_count = len(state_files)

    est_mean = float(np.asarray(results.describe(qoi, "mean")).item())
    est_var = float(np.asarray(results.describe(qoi, "var")).item())
    est_s1 = {k: float(np.asarray(v).item()) for k, v in results.sobols_first(qoi).items()}

    _, _, _, raw_sobols = analysis.get_pce_sobol_indices(qoi, typ="all")
    param_names = list(bounds.keys())
    est_st = {
        name: float(sum(np.asarray(val).item() for key, val in raw_sobols.items() if idx in key))
        for idx, name in enumerate(param_names)
    }

    # Evaluate surrogate shape across the full discrete parameter grid
    surrogate = results.surrogate()
    grid_points = list(itertools.product(*(range(bounds[n][0], bounds[n][1] + 1) for n in param_names)))
    preds = np.array(
        [float(surrogate(dict(zip(param_names, pt, strict=True)))[qoi]) for pt in grid_points],
        dtype=float,
    )
    exact_vals = np.array([model.evaluate_float(dict(zip(param_names, pt, strict=True))) for pt in grid_points])
    max_shape_rel_err = float(np.max(np.abs(preds - exact_vals) / np.abs(exact_vals)))

    failures: list[str] = []

    if run_count == 0:
        failures.append("No mock program executions occurred.")
    if all_mismatches:
        failures.append(f"Hardware state mismatches ({len(all_mismatches)}): {all_mismatches[:3]}")

    mean_rel_err = abs(est_mean - model.exact_mean) / model.exact_mean
    var_rel_err = abs(est_var - model.exact_variance) / model.exact_variance
    if mean_rel_err > tol:
        failures.append(f"Mean rel error {mean_rel_err:.2e} > {tol:.2e}")
    if var_rel_err > tol:
        failures.append(f"Variance rel error {var_rel_err:.2e} > {tol:.2e}")
    if max_shape_rel_err > shape_tol:
        failures.append(f"Surrogate shape max rel error {max_shape_rel_err:.2e} > {shape_tol:.2e}")

    print(f"\n=== EnergyUQ Validation Report ({model_name}) ===")
    print(f"Runs executed      : {run_count}")
    print(f"Wiring mismatches  : {len(all_mismatches)}")
    print(f"Mean               : got {est_mean:,.2f} | expected {model.exact_mean:,.2f} (rel err {mean_rel_err:.2e})")
    print(f"Variance           : got {est_var:,.2f} | expected {model.exact_variance:,.2f} (rel err {var_rel_err:.2e})")
    print(f"Surrogate max err  : {max_shape_rel_err:.2e} across {len(grid_points)} grid points")
    print("\nSobol Indices (First / Total):")
    for name in param_names:
        exp_1 = model.exact_sobols_first[name]
        exp_t = model.exact_sobols_total[name]
        got_1 = est_s1[name]
        got_t = est_st[name]
        err_1 = abs(got_1 - exp_1)
        err_t = abs(got_t - exp_t)
        if err_1 > tol:
            failures.append(f"S1[{name}] error {err_1:.2e} > {tol:.2e}")
        if err_t > tol:
            failures.append(f"ST[{name}] error {err_t:.2e} > {tol:.2e}")
        print(
            f"  {name:10s} | S1: {got_1:.5f} (exp {exp_1:.5f}, err {err_1:.2e}) "
            f"| ST: {got_t:.5f} (exp {exp_t:.5f}, err {err_t:.2e})"
        )

    expected_interactions = {
        tuple(sorted(param_names.index(p) for p in group)): val
        for group, val in model.exact_sobol_interactions.items()
    }
    higher_order_keys = sorted(
        {k for k in raw_sobols if len(k) >= 2} | set(expected_interactions.keys()),
        key=lambda k: (len(k), k),
    )

    max_higher_err = 0.0
    print("\nHigher-Order Sobol Indices:")
    for key in higher_order_keys:
        exp_inter = expected_interactions.get(key, 0.0)
        got_inter = float(np.asarray(raw_sobols.get(key, 0.0)).item())
        inter_err = abs(got_inter - exp_inter)
        max_higher_err = max(max_higher_err, inter_err)
        label = "x".join(param_names[idx] for idx in key)
        if inter_err > tol:
            failures.append(f"S[{label}] error {inter_err:.2e} > {tol:.2e}")
        if exp_inter > 0.0 or got_inter > 1e-6 or inter_err > tol:
            print(f"  {label:20s} | S{len(key)}: {got_inter:.5f} (exp {exp_inter:.5f}, err {inter_err:.2e})")
    print(f"  Checked {len(higher_order_keys)} higher-order terms (max err {max_higher_err:.2e})")

    if failures:
        print("\nVALIDATION FAILED:")
        for msg in failures:
            print(f"  - {msg}")
        return False

    print("\nVALIDATION PASSED")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate EnergyUQ on a mock computer with analytical functions.")
    parser.add_argument(
        "model",
        nargs="?",
        default="bilinear",
        choices=[*VALIDATION_MODELS.keys(), "all"],
        help="Analytical test function to run (default: bilinear). Use 'all' to run all models.",
    )
    parser.add_argument("--tol", type=float, default=1e-3, help="Moment and Sobol tolerance (default: 1e-3)")
    parser.add_argument("--shape-tol", type=float, default=1e-3, help="Surrogate shape tolerance (default: 1e-3)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    models = list(VALIDATION_MODELS.keys()) if args.model == "all" else [args.model]
    all_ok = all(run_validation(model_name=m, tol=args.tol, shape_tol=args.shape_tol) for m in models)
    sys.exit(0 if all_ok else 1)
