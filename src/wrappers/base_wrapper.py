import subprocess
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from textwrap import indent
from time import perf_counter

from ..machines import Machine, ParamSpec, default_machine_params
from ..programs import Program
from ..util.data import EnergyReading, ExecutionParams, compute_edp


def prepare_and_execute(
    machine: Machine,
    program: type[Program],
    params: ExecutionParams,
    args: None | Iterable[str],
    repeats: int = 1,
    param_specs: Mapping[str, ParamSpec] | None = None,
):
    if not args:
        args = []

    specs = default_machine_params() if param_specs is None else param_specs
    for name, value in list(params.values.items()):
        spec = specs.get(name)
        if spec is None:
            continue
        if spec.mode == "ignore":
            params.values.pop(name, None)
            continue
        if spec.enabled(machine):
            spec.apply(machine, value, params.env)

    for name, spec in specs.items():
        if spec.mode == "exclude" and spec.enabled(machine):
            fixed_val = spec.resolved_fixed_value(machine)
            params.values[name] = fixed_val
            spec.apply(machine, fixed_val, params.env)

    n = max(1, int(repeats))
    energies, times, edps = [], [], []
    for _ in range(n):
        accum, t = run(machine, program, params, args)
        r = report(accum, t)
        energies.append(r["energy_uj"])
        times.append(r["time"])
        edps.append(r["EDP"])
    return {
        "energy_uj": mean(energies),
        "EDP": mean(edps),
        "time": mean(times),
    }

def mean(arr):
    return sum(arr) / len(arr)


def pick_reader(machine: Machine):
    if machine.energy_reader == "intel-rapl":
        reader: EnergyReader = intel_rapl(machine)
    elif machine.energy_reader == "cray":
        reader: EnergyReader = cray()
    else:
        raise RuntimeError("Couldn't find a way to read energy counters, do i have permission?")
    return reader

def run(
        machine: Machine,
        program: type[Program],
        params: ExecutionParams,
        parameter_list: Iterable[str]
    ):
    reading = (reader := pick_reader(machine)).all_energy()
    t = perf_counter()

    print()
    result = program.run(params, parameter_list)
    print()

    delta = perf_counter() - t
    end = reader.all_energy(reading)

    output_CompletedProcess(program.name, result)
    result.check_returncode()

    return reader.accumulate(end), delta


def report(used_energy: int, elapsed: float):
    print(f"Energy (μJ): {used_energy}")
    print(f"Time elapsed (s): {elapsed}")

    return {
        "energy_uj": used_energy,
        "EDP": float(compute_edp(used_energy, elapsed)),
        "time": elapsed
    }
class EnergyReader(ABC):
    @abstractmethod
    def accumulate(self, readings: list[EnergyReading]) -> int: pass
    @abstractmethod
    def energy(self, counter) -> int: pass
    @abstractmethod
    def all_energy(
        self,
        start: None | list[EnergyReading] = None
    ) -> list[EnergyReading]: pass


class intel_rapl(EnergyReader):
    def __init__(self, machine: Machine) -> None:
        super().__init__()
        self.packages = machine.package
        self.sub_packages = machine.sub_package
        
    def accumulate(self, readings: list[EnergyReading]):
        # If package-level readings (sub_package < 0) are present, accumulate only those
        # to avoid double-counting sub-domains (e.g. core, dram)
        # which are already included in package energy.
        has_package_level = any(reading.sub_package < 0 for reading in readings)
        target_readings = (
            [r for r in readings if r.sub_package < 0]
            if has_package_level
            else readings
        )

        used_energy = 0
        for reading in target_readings:
            socket = f"{reading.package}{self.sub_package_sufix(reading.sub_package)}"
            max_energy = self.max_energy_range_uj(socket)
            # it can technically wrap around twice or more,
            # so we shouldn't run it for longer than a whole day or something
            if reading.start > reading.end:
                used_energy += (reading.end + max_energy) - reading.start
            else:  
                used_energy += reading.end - reading.start
        return used_energy

    def max_energy_range_uj(self, socket) -> int:
        result = (
            Path(f"/sys/class/powercap/intel-rapl:{socket}/max_energy_range_uj").read_text()
        )
        return int(result)

    def energy(self, counter) -> int:
        result = Path(f"/sys/class/powercap/intel-rapl:{counter}/energy_uj").read_text()
        return int(result)
    
    def all_energy(
            self,
            start: None | list[EnergyReading] = None
        ) -> list[EnergyReading]:
        if start is not None:
            return [
                replace(reading, end=self.get_energy(reading=reading))
                for reading in start
            ]
        return [
            EnergyReading(
                self.get_energy(package=package, sub_package=sub_package),
                -1,
                package,
                sub_package
            )
            for package in self.packages
            for sub_package in self.sub_packages
        ]
    
    def get_energy(
            self,
            package: int = -1,
            sub_package: int= -1,
            reading: EnergyReading | None = None
        ):
        if reading:
            package = int(reading.package)
            sub_package = reading.sub_package
        return self.energy(f"{package}{self.sub_package_sufix(sub_package)}")
    
    @staticmethod
    def sub_package_sufix(sub_package: int):
        return f":{sub_package}" if sub_package >= 0 else ""


#https://cray-hpe.github.io/docs-csm/en-17/operations/power_management/user_access_to_compute_node_power_data/
class cray(EnergyReader):
    def accumulate(self, readings: list[EnergyReading]):
        return int(sum(reading.end - reading.start for reading in readings))

    def energy(self, counter) -> int:
        result = Path(f"/sys/cray/pm_counters/{counter}").read_text()
        
        return int(result.split()[0]) * 1_000_000
    
    def all_energy(
            self,
            start: None | list[EnergyReading] = None
        ) -> list[EnergyReading]:
        if start is not None:
            return [replace(reading, end=self.energy(reading.package))
                    for reading in start]
        return [
            EnergyReading(self.energy(package), -1, package, -1)
            for package in ("cpu_energy", "memory_energy")
        ]

def output_CompletedProcess(
        name: str,
        result: subprocess.CompletedProcess,
        quiet_success = False
    ):
    success = result.returncode == 0
    if quiet_success and success:
        pretty_str = pretty_out(f"{name}", "Done")
    else:
        pretty_str = pretty_out(
            f"{name}",
            pretty_out("ExitStatus", result.returncode),
            pretty_out("Stdout", result.stdout),
            pretty_out("Stderr", result.stderr),
        )
    print(pretty_str)


def pretty_out(name: str, *args):
    # Removes falsey values, like "", 0, [], etc
    args = [arg for arg in args if arg]
    if len(args) < 1:
        return ""
    INDENTATION = "    "

    out = "\n".join(str(arg) for arg in args)
    out = out.rstrip("\n")
    out = f"{name}\n{indent(out, INDENTATION)}" if "\n" in out else f"{name}: {out}"
    return out
