import json
from dataclasses import dataclass, field
from pathlib import Path

from src.machines import Machine, ParamSpec
from src.util.data import EnergyReading
from src.wrappers.base_wrapper import EnergyReader

from .analytical import AnalyticalModel


@dataclass
class MockComputerState:
    """In-memory state of the fake computer updated by mock hardware setters."""

    freq: int | None = None
    boost: str | None = None
    numa: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    last_params: dict[str, int] = field(default_factory=dict)
    run_count: int = 0
    mismatches: list[str] = field(default_factory=list)

    def save(self, path: Path = Path("mock_state.json")) -> None:
        path.write_text(json.dumps({
            "freq": self.freq,
            "boost": self.boost,
            "numa": self.numa,
            "env": self.env,
            "last_params": self.last_params,
            "run_count": self.run_count,
            "mismatches": self.mismatches,
        }), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = Path("mock_state.json")) -> "MockComputerState":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)


def make_mock_machine() -> Machine:
    """Create a deterministic fake multi-node Machine for validation."""
    return Machine(
        name="mock-computer",
        freq=[1_000_000, 2_000_000, 3_000_000],
        max_threads=4,
        places=["threads", "cores", "sockets"],
        proc_bind=["close", "spread"],
        turbo_boost=["false", "true"],
        has_numa=True,
        numactl=["false", "true"],
        boost_setter="mock",
        numa_setter="mock",
        freq_getter="mock",
        freq_setter="mock",
        energy_reader="mock",
        energy_accum="mock",
    )


def make_mock_param_specs(state: MockComputerState) -> dict[str, ParamSpec]:
    """Create ParamSpecs wired to MockComputerState instead of real OS/sysfs setters."""

    def apply_freq(m: Machine, v: int, _env: dict[str, str]) -> None:
        state.freq = m.freq[v]

    def apply_places(m: Machine, v: int, env: dict[str, str]) -> None:
        val = m.places[v]
        env["OMP_PLACES"] = val
        state.env["OMP_PLACES"] = val

    def apply_binding(m: Machine, v: int, env: dict[str, str]) -> None:
        val = m.proc_bind[v]
        env["OMP_PROC_BIND"] = val
        state.env["OMP_PROC_BIND"] = val

    def apply_boost(m: Machine, v: int, _env: dict[str, str]) -> None:
        state.boost = m.turbo_boost[v]

    def apply_numa(m: Machine, v: int, _env: dict[str, str]) -> None:
        state.numa = m.numactl[v]

    specs = (
        ParamSpec(name="N_THREADS", bounds=lambda m: (1, m.max_threads)),
        ParamSpec(
            name="CLK",
            bounds=lambda m: (0, len(m.freq) - 1),
            apply=apply_freq,
            unit="Hz",
            display_bounds=lambda m: (min(m.freq), max(m.freq)),
        ),
        ParamSpec(name="PLACES", bounds=lambda m: (0, len(m.places) - 1), apply=apply_places),
        ParamSpec(name="BINDING", bounds=lambda m: (0, len(m.proc_bind) - 1), apply=apply_binding),
        ParamSpec(name="BOOST", bounds=lambda m: (0, len(m.turbo_boost) - 1), apply=apply_boost),
        ParamSpec(
            name="NUMA",
            bounds=lambda m: (0, len(m.numactl) - 1),
            enabled=lambda m: m.has_numa,
            apply=apply_numa,
        ),
    )
    return {spec.name: spec for spec in specs}


class MockEnergyReader(EnergyReader):
    """EnergyReader that evaluates the analytical model for the active mock run."""

    def __init__(self, state: MockComputerState, model: AnalyticalModel) -> None:
        self.state = state
        self.model = model

    def energy(self, counter) -> int:
        return 0

    def all_energy(self, start: list[EnergyReading] | None = None) -> list[EnergyReading]:
        if start is None:
            return [EnergyReading(start=0, end=-1, package=0, sub_package=-1)]
        current = MockComputerState.load()
        end_uj = self.model.evaluate_uj(current.last_params)
        return [EnergyReading(start=r.start, end=end_uj, package=r.package, sub_package=r.sub_package) for r in start]

    def accumulate(self, readings: list[EnergyReading]) -> int:
        return sum(r.end - r.start for r in readings)
