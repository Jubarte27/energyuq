from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from ..util.system import try_exec, try_exec_shell
from .machine import Machine


def set_boost(machine: Machine, value: int) -> str | None:
    if machine.boost_setter == "cpufreq":
        boost = "0" if machine.turbo_boost[value] == "false" else "1"
        Path("/sys/devices/system/cpu/cpufreq/boost").write_text(boost)
        return machine.boost_setter
    if machine.boost_setter == "intel_pstate":
        boost = "1" if machine.turbo_boost[value] == "false" else "0"
        Path("/sys/devices/system/cpu/intel_pstate/no_turbo").write_text(boost)
        return machine.boost_setter

    raise RuntimeError(f"Unable to use {machine.boost_setter} for setting turbo boost, do i have permission?")


def set_numa(machine: Machine, value: int) -> str | None:
    if machine.numa_setter == "sysctl":
        numa = "0" if machine.numactl[value] == "false" else "1"
        if try_exec([["sudo", "/sbin/sysctl", f"kernel.numa_balancing={numa}"]]):
            return machine.numa_setter

    raise RuntimeError(f"Unable to use {machine.numa_setter} for setting numa balancing, do i have permission?")


def set_freq(machine: Machine, frequency: int) -> str | None:
    if machine.freq_setter == "cpufreq-set" and try_exec_shell([
        "; ".join(f"cpufreq-set --cpu {cpu} --governor userspace" for cpu in range(machine.max_threads)),
        "; ".join(f"cpufreq-set --cpu {cpu} --freq {frequency}" for cpu in range(machine.max_threads)),
    ]):
        return machine.freq_setter

    if machine.freq_setter == "cpupower" and try_exec_shell([
        f"cpupower frequency-set --governor userspace; cpupower frequency-set --freq {frequency}"
    ]):
        return machine.freq_setter

    if machine.freq_getter == "slurm":
        return machine.freq_setter

    raise RuntimeError(
        f"Unable to use {machine.freq_setter} for setting cpu frequency, "
        "do i have permission?"
    )


def cpu_set(machine: Machine, freq_level: int) -> None:
    set_freq(machine, machine.freq[freq_level])


def _set_env(key: str, value: str, env: dict[str, str]) -> None:
    env[key] = value


@dataclass(frozen=True)
class ParamSpec:
    """Declarative specification for a variable machine or runtime parameter."""

    name: str
    bounds: Callable[[Machine], tuple[int, int]]
    enabled: Callable[[Machine], bool] = lambda _m: True
    apply: Callable[[Machine, int, dict[str, str]], None] = lambda _m, _v, _env: None
    unit: str | None = None
    display_bounds: Callable[[Machine], tuple[int, int]] | None = None

    def default_value(self, machine: Machine) -> int:
        return self.bounds(machine)[1]


def default_machine_params() -> dict[str, ParamSpec]:
    """Return a fresh mapping of the built-in variable machine parameters."""
    specs = (
        ParamSpec(
            name="N_THREADS",
            bounds=lambda m: (1, m.max_threads),
        ),
        ParamSpec(
            name="CLK",
            bounds=lambda m: (0, len(m.freq) - 1),
            apply=lambda m, v, _env: cpu_set(m, v),
            unit="Hz",
            display_bounds=lambda m: (min(m.freq), max(m.freq)) if m.freq else (0, 0),
        ),
        ParamSpec(
            name="PLACES",
            bounds=lambda m: (0, len(m.places) - 1),
            apply=lambda m, v, env: _set_env("OMP_PLACES", m.places[v], env),
        ),
        ParamSpec(
            name="BINDING",
            bounds=lambda m: (0, len(m.proc_bind) - 1),
            apply=lambda m, v, env: _set_env("OMP_PROC_BIND", m.proc_bind[v], env),
        ),
        ParamSpec(
            name="BOOST",
            bounds=lambda m: (0, len(m.turbo_boost) - 1),
            apply=lambda m, v, _env: set_boost(m, v),
        ),
        ParamSpec(
            name="NUMA",
            bounds=lambda m: (0, len(m.numactl) - 1),
            enabled=lambda m: m.has_numa,
            apply=lambda m, v, _env: set_numa(m, v),
        ),
    )
    return {spec.name: spec for spec in specs}


def active_params(
    machine: Machine,
    param_specs: Mapping[str, ParamSpec] | None = None,
) -> list[ParamSpec]:
    """Return all parameters in param_specs enabled for the given machine."""
    specs = default_machine_params() if param_specs is None else param_specs
    return [spec for spec in specs.values() if spec.enabled(machine)]
