from collections.abc import Iterable
from subprocess import CompletedProcess
from typing import ClassVar

from src.programs.program import Program
from src.util.data import ExecutionParams

from .mock_computer import MockComputerState


def make_validation_program(state: MockComputerState) -> type[Program]:
    """Create a Program class bound to MockComputerState that verifies hardware wiring."""

    class ValidationProgram(Program):
        name: ClassVar[str] = "ValidationProgram"

        @classmethod
        def run(cls, params: ExecutionParams, args: Iterable[str]) -> CompletedProcess[str]:
            mach = params.machine
            expected_freq = mach.freq[params.freq_level]
            expected_boost = mach.turbo_boost[params.boost]
            expected_numa = mach.numactl[params.numa] if params.numa is not None else None
            expected_places = mach.places[params.place_wideness]
            expected_binding = mach.proc_bind[params.binding]

            checks = [
                ("freq", state.freq, expected_freq),
                ("boost", state.boost, expected_boost),
                ("numa", state.numa, expected_numa),
                ("OMP_PLACES", params.env.get("OMP_PLACES"), expected_places),
                ("OMP_PROC_BIND", params.env.get("OMP_PROC_BIND"), expected_binding),
            ]
            for label, got, expected in checks:
                if got != expected:
                    state.mismatches.append(f"run#{state.run_count + 1} {label}: got {got!r}, expected {expected!r}")

            state.last_params = dict(params.values)
            state.run_count += 1
            state.save()
            return CompletedProcess(args=["validation"], returncode=0, stdout="", stderr="")

        @classmethod
        def report(cls) -> None:
            pass

    return ValidationProgram
