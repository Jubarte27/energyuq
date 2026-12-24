from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from ..util.system import try_exec, try_exec_shell
from .machine import Machine

ParamMode = Literal["include", "exclude", "ignore"]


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
    can_apply: Callable[[Machine], bool] = lambda _m: True
    unit: str | None = None
    display_bounds: Callable[[Machine], tuple[int, int]] | None = None
    mode: ParamMode = "include"
    fixed_value: int | None = None

    def default_value(self, machine: Machine) -> int:
        return self.bounds(machine)[1]

    def resolved_fixed_value(self, machine: Machine) -> int:
        return self.fixed_value if self.fixed_value is not None else self.default_value(machine)


def default_machine_params() -> dict[str, ParamSpec]:
    """Return a fresh mapping of the built-in variable machine parameters."""
    specs = (
        ParamSpec(
            name="N_THREADS",
            bounds=lambda m: (1, m.max_threads),
            can_apply=lambda m: m.max_threads >= 1,
        ),
        ParamSpec(
            name="CLK",
            bounds=lambda m: (0, len(m.freq) - 1),
            apply=lambda m, v, _env: cpu_set(m, v),
            can_apply=lambda m: bool(m.freq) and m.freq != [0] and m.freq_setter is not None,
            unit="Hz",
            display_bounds=lambda m: (min(m.freq), max(m.freq)) if m.freq else (0, 0),
        ),
        ParamSpec(
            name="PLACES",
            bounds=lambda m: (0, len(m.places) - 1),
            apply=lambda m, v, env: _set_env("OMP_PLACES", m.places[v], env),
            can_apply=lambda m: bool(m.places),
        ),
        ParamSpec(
            name="BINDING",
            bounds=lambda m: (0, len(m.proc_bind) - 1),
            apply=lambda m, v, env: _set_env("OMP_PROC_BIND", m.proc_bind[v], env),
            can_apply=lambda m: bool(m.proc_bind),
        ),
        ParamSpec(
            name="BOOST",
            bounds=lambda m: (0, len(m.turbo_boost) - 1),
            apply=lambda m, v, _env: set_boost(m, v),
            can_apply=lambda m: bool(m.turbo_boost) and m.boost_setter is not None,
        ),
        ParamSpec(
            name="NUMA",
            bounds=lambda m: (0, len(m.numactl) - 1),
            enabled=lambda m: m.has_numa,
            apply=lambda m, v, _env: set_numa(m, v),
            can_apply=lambda m: m.has_numa and bool(m.numactl) and m.numa_setter is not None,
        ),
    )
    return {spec.name: spec for spec in specs}


def active_params(
    machine: Machine,
    param_specs: Mapping[str, ParamSpec] | None = None,
) -> list[ParamSpec]:
    """Return all parameters in param_specs included and enabled for the given machine."""
    specs = default_machine_params() if param_specs is None else param_specs
    return [
        spec for spec in specs.values()
        if spec.mode == "include" and spec.enabled(machine)
    ]


def _resolve_param_name(raw_name: str, name_map: Mapping[str, str]) -> str:
    key = raw_name.strip().upper()
    if key not in name_map:
        available = ", ".join(name_map.values())
        raise ValueError(f"Unknown parameter '{raw_name}'. Available parameters: {available}")
    return name_map[key]


def _parse_exclude_item(item: str) -> tuple[str, int | None]:
    if "=" in item:
        name, raw_val = item.split("=", 1)
        try:
            return name.strip(), int(raw_val.strip())
        except ValueError as e:
            raise ValueError(
                f"Invalid fixed value in '{item}': expected an integer after '='"
            ) from e
    return item.strip(), None


def configure_params(
    machine: Machine,
    *,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    ignore: Sequence[str] = (),
    base_specs: Mapping[str, ParamSpec] | None = None,
) -> dict[str, ParamSpec]:
    """Build parameter specs with include/exclude/ignore modes and validate machine capability."""
    specs = dict(default_machine_params() if base_specs is None else base_specs)
    name_map = {k.upper(): k for k in specs}

    assigned: dict[str, tuple[ParamMode, int | None]] = {}

    def _assign(canonical: str, mode: ParamMode, fixed_value: int | None = None) -> None:
        if canonical in assigned:
            prev_mode, _ = assigned[canonical]
            raise ValueError(
                f"Parameter '{canonical}' specified multiple times ({prev_mode} and {mode})."
            )
        assigned[canonical] = (mode, fixed_value)

    for item in include:
        _assign(_resolve_param_name(item, name_map), "include")

    for item in exclude:
        raw_name, fixed_val = _parse_exclude_item(item)
        canonical = _resolve_param_name(raw_name, name_map)
        if fixed_val is not None:
            low, high = specs[canonical].bounds(machine)
            if not (low <= fixed_val <= high):
                raise ValueError(
                    f"Fixed value {fixed_val} for '{canonical}' is out of bounds [{low}, {high}]."
                )
        _assign(canonical, "exclude", fixed_val)

    for item in ignore:
        _assign(_resolve_param_name(item, name_map), "ignore")

    configured: dict[str, ParamSpec] = {}
    for name, spec in specs.items():
        if name in assigned:
            mode, fixed_val = assigned[name]
        else:
            mode = "include" if spec.enabled(machine) else "ignore"
            fixed_val = None

        if mode in ("include", "exclude") and (not spec.enabled(machine) or not spec.can_apply(machine)):
            raise RuntimeError(
                f"Parameter '{name}' is set to '{mode}', but cannot be configured on machine "
                f"'{machine.name}'. Use --ignore {name} to skip it."
            )

        configured[name] = replace(spec, mode=mode, fixed_value=fixed_val)

    if not any(spec.mode == "include" and spec.enabled(machine) for spec in configured.values()):
        raise ValueError("At least one parameter must be included for UQ sampling.")

    return configured


def export_param_modes(param_specs: Mapping[str, ParamSpec]) -> dict[str, dict[str, Any]]:
    """Serialize parameter modes and fixed values to a JSON-compatible mapping."""
    return {
        name: {"mode": spec.mode, "fixed_value": spec.fixed_value}
        for name, spec in param_specs.items()
    }


def import_param_modes(
    machine: Machine,
    data: Mapping[str, Any],
    base_specs: Mapping[str, ParamSpec] | None = None,
) -> dict[str, ParamSpec]:
    """Reconstruct configured ParamSpecs from a serialized mode mapping."""
    include: list[str] = []
    exclude: list[str] = []
    ignore: list[str] = []
    for name, cfg in data.items():
        if not isinstance(cfg, Mapping):
            continue
        mode = cfg.get("mode", "include")
        fixed_value = cfg.get("fixed_value")
        if mode == "include":
            include.append(name)
        elif mode == "exclude":
            exclude.append(f"{name}={fixed_value}" if fixed_value is not None else name)
        elif mode == "ignore":
            ignore.append(name)
    return configure_params(
        machine,
        include=include,
        exclude=exclude,
        ignore=ignore,
        base_specs=base_specs,
    )
