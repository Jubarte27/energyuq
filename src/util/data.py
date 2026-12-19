import os
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, cast

import dill
import numpy as np
import pandas as pd
from easyvvuq.analysis.sc_analysis import SCAnalysis, SCAnalysisResults
from easyvvuq.campaign import Campaign
from easyvvuq.sampling.stochastic_collocation import SCSampler
from pandas import DataFrame

from src.util.constants import QOI, QOIS

from ..machines.machine import Machine
from ..machines.params import ParamSpec, default_machine_params


def compute_edp(energy_uj: Any, time: Any) -> Any:
    """Calculate Energy-Delay Product from energy in μJ and time in seconds."""
    return (energy_uj * 1e-6) * time

_TYPE_HANDLERS = {
        (np.integer, int): int,
        (np.floating, float): float,
        np.ndarray: lambda o: o.tolist(),
        (set, tuple, list): lambda o: [to_serializable_primitive(x) for x in o],
        dict: lambda o: {str(k): to_serializable_primitive(v) for k, v in o.items()},
        Path: str,
    }

def to_serializable_primitive(obj: Any) -> Any:
    """Convert numpy, pandas, dataclass, and path types to standard JSON/msgpack serializable types."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    
    for types, handler in _TYPE_HANDLERS.items():
        if isinstance(obj, types):
            return handler(obj)
    try:
        if pd.isna(cast(Any,obj)):
            return None
    except ValueError:
        pass
    return obj


@dataclass
class ExecutionParams:
    machine: Machine
    values: dict[str, int] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)

    @property
    def n_threads(self) -> int:
        return self.values.get("N_THREADS", self.machine.max_threads)

    @property
    def freq_level(self) -> int:
        return self.values.get("CLK", len(self.machine.freq) - 1)

    @property
    def place_wideness(self) -> int:
        return self.values.get("PLACES", len(self.machine.places) - 1)

    @property
    def binding(self) -> int:
        return self.values.get("BINDING", len(self.machine.proc_bind) - 1)

    @property
    def boost(self) -> int:
        return self.values.get("BOOST", len(self.machine.turbo_boost) - 1)

    @property
    def numa(self) -> int | None:
        return self.values.get("NUMA")

    @classmethod
    def from_dict(cls, machine: Machine, data: dict[str, Any]) -> "ExecutionParams":
        values = {
            str(k): int(v)
            for k, v in data.items()
            if v is not None and str(v).strip() != ""
        }
        return cls(machine=machine, values=values)

class ExecuteWrapper:
    def __init__(self, function: Callable[[dict[str, Any]], Any]):
        self.function = dill.dumps(function)

    def start(self, previous: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if not previous:
            return None
        rundir = previous.get("rundir")
        old_dir = os.getcwd() if rundir else None
        try:
            if rundir:
                os.chdir(rundir)
            dill.loads(self.function)(previous["run_info"]["params"])
        finally:
            if old_dir:
                os.chdir(old_dir)
        return previous

    def finished(self) -> bool:
        return True

    def finalise(self) -> None:
        pass

    def succeeded(self) -> bool:
        return True


class EnergyUQCampaign:
    """Encapsulates an EasyVVUQ Campaign along with EnergyUQ metadata:
    root directory, machine profile.
    """

    def __init__(
        self,
        campaign: Campaign,
        root_path: Path | str,
        machine: Machine,
        qoi: str = QOI,
        qois: list[str] = QOIS,
        repeats: int = 1,
        param_specs: Mapping[str, ParamSpec] | None = None,
    ):
        self.campaign: Campaign = campaign
        self.root_path = Path(root_path)
        self.machine: Machine = machine
        self.qoi = qoi
        self.qois = qois
        self.repeats = repeats
        self.param_specs: dict[str, ParamSpec] = (
            dict(param_specs) if param_specs is not None else default_machine_params()
        )

    @property
    def sampler(self) -> SCSampler:
        return cast(SCSampler, self.campaign.get_active_sampler())

    def get_collation_result(self):
        return self.campaign.get_collation_result()

    def get_last_analysis(self):
        return self.campaign.get_last_analysis()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.campaign, name)

    def __repr__(self) -> str:
        camp_name = getattr(self.campaign, "campaign_name", None)
        return (
            f"EnergyUQCampaign(name={camp_name!r}, "
            f"root_path={self.root_path}, machine={self.machine.name}, "
            f"qoi={self.qoi}, repeats={self.repeats} "
        )

@dataclass
class EnergyReading:
    start: int
    end: int
    package: int | str
    sub_package: int


@dataclass
class limit:
    lower: int | float
    upper: int | float

@dataclass
class Result:
    df: DataFrame
    qois: list[str]

@dataclass
class EasyResult(Result):
    analysis: SCAnalysis
    campaign: EnergyUQCampaign
    sampler: SCSampler
    results: SCAnalysisResults
