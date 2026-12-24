import argparse

from dotenv import load_dotenv

load_dotenv()

from src import energyuq
from src.machines import configure_params, default_machine_params, guess_machine
from src.programs.benchmark import ExecuteSH


def parse_args():
    parser = argparse.ArgumentParser(description="Run or resume an EnergyUQ campaign.")
    parser.add_argument(
        "benchmark",
        nargs="?",
        default="FAKEWORK",
        help="Benchmark name (HPCG, JA, PO, etc). Default: FAKEWORK",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume latest run or run from --dir",
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="Run directory to save to or resume from",
    )
    parser.add_argument(
        "--max-refinements",
        type=int,
        default=100,
        help="Maximum number of refinement iterations (default: 100)",
    )
    parser.add_argument(
        "--min-runs",
        type=int,
        default=0,
        help="Minimum number of total runs (default: 0)",
    )
    parser.add_argument(
        "--stable-mode",
        type=str,
        default="consecutive",
        choices=["consecutive", "relaxed"],
        help="Convergence mode",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=4,
        help="How many stable steps are needed for convergence, or the window size for relaxed",
    )
    parser.add_argument(
        "--relaxed-patience",
        type=int,
        default=3,
        help="How many stable stable steps inside the window are needed for convergence",
    )
    parser.add_argument(
        "--mean-tol",
        type=float,
        default=0.01,
        help="Relative mean-change tolerance (default: 0.01)",
    )
    parser.add_argument(
        "--var-tol",
        type=float,
        default=0.05,
        help="Relative variance-change tolerance (default: 0.05)",
    )
    parser.add_argument(
        "--force-two",
        action="store_true",
        help="Enforces at least order 2 for every dimension at the beginning",
    )
    parser.add_argument(
        "--pack",
        action="store_true",
        help="Compress into tar.gz at the end",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of times to run each program per sample; means are returned as qois (default: 3)",
    )
    available_params = ", ".join(default_machine_params().keys())
    parser.add_argument(
        "--include",
        nargs="+",
        default=[],
        metavar="PARAM",
        help=f"Parameters to include in UQ sampling ({available_params})",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        default=[],
        metavar="PARAM[=VALUE]",
        help=(
            "Parameters to exclude from UQ sampling while still setting them to a fixed "
            f"value (default or VALUE) ({available_params})"
        ),
    )
    parser.add_argument(
        "--ignore",
        nargs="+",
        default=[],
        metavar="PARAM",
        help=f"Parameters to ignore completely (not sampled and not set) ({available_params})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    try:
        benchmark = next(
            b for b in ExecuteSH.__subclasses__()
            if b.__name__.lower() == args.benchmark.lower()
        )
    except StopIteration as e:
        raise ValueError(f"Unknown benchmark {args.benchmark}") from e

    mach = guess_machine()
    has_param_flags = bool(args.include or args.exclude or args.ignore)
    param_specs = (
        configure_params(
            mach,
            include=args.include,
            exclude=args.exclude,
            ignore=args.ignore,
        )
        if (not args.resume or has_param_flags)
        else None
    )

    campaign, analysis = energyuq.create(
        benchmark,
        mach,
        dir=args.dir,
        resume=args.resume,
        repeats=args.repeats,
        param_specs=param_specs,
    )

    energyuq.refine_and_analyse(
        campaign,
        analysis,
        max_number_of_refinements=args.max_refinements,
        min_number_of_samples=args.min_runs,
        mean_tol=args.mean_tol,
        var_tol=args.var_tol,
        stable_mode=args.stable_mode,
        patience=args.patience,
        relaxed_patience=args.relaxed_patience,
        save_dir=args.dir,
        force_two=args.force_two
    )
