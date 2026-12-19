from collections.abc import Mapping
from typing import Any

import numpy as np
from matplotlib.lines import Line2D

from .. import energyuq
from ..machines import Machine, ParamSpec, default_machine_params
from ..util.data import limit
from .diagnostics import PlotterDiagnosticsMixin
from .grid import PlotterGridMixin
from .layout import (
    PlotterLayoutMixin,
    get_machine,
    mostly_square_grid,
    pad_to_even_and_split,
)
from .sobol import PlotterSobolMixin
from .units import DEFAULT_PARAM_UNITS, PlotterUnitsMixin


class Plotter(
    PlotterUnitsMixin,
    PlotterLayoutMixin,
    PlotterGridMixin,
    PlotterSobolMixin,
    PlotterDiagnosticsMixin,
):
    """
    Self-contained plotter for single-run and multi-dimensional EnergyUQ evaluation results.
    
    Encapsulates all visualization logic, machine parameter scaling, axis bound calculations,
    and figure formatting without relying on global state.
    """

    def __init__(
        self,
        machine: Machine | None = None,
        units: dict[str, Any] | None = None,
        param_specs: Mapping[str, ParamSpec] | None = None,
    ):
        self.machine: Machine | None = machine
        self.param_specs: dict[str, ParamSpec] = (
            dict(param_specs) if param_specs is not None else default_machine_params()
        )
        self.units: dict[str, Any] = {
            **DEFAULT_PARAM_UNITS,
            **{spec.name: spec.unit for spec in self.param_specs.values() if spec.unit},
        }
        if units:
            self.units.update(units)

        self.labels: np.ndarray = np.array([], dtype=str)
        self.values: np.ndarray = np.array([], dtype=limit)
        if machine is not None:
            self.init(machine, units=units, param_specs=self.param_specs)

    @classmethod
    def from_result(
        cls,
        result: Any,
        units: dict[str, Any] | None = None,
        param_specs: Mapping[str, ParamSpec] | None = None,
    ) -> "Plotter":
        """Create a Plotter configured from the machine and parameters inside result."""
        mach = get_machine(result)
        specs = param_specs
        if specs is None:
            if hasattr(result, "param_specs"):
                specs = result.param_specs
            elif hasattr(result, "campaign") and hasattr(result.campaign, "param_specs"):
                specs = result.campaign.param_specs
        return cls(machine=mach, units=units, param_specs=specs)

    def init(
        self,
        mach: Machine,
        units: dict[str, Any] | None = None,
        param_specs: Mapping[str, ParamSpec] | None = None,
    ):
        """Initialize parameter boundaries, labels, and grid layout for the given machine."""
        self.machine = mach
        if param_specs is not None:
            self.param_specs = dict(param_specs)
        if units:
            self.units.update(units)

        _, vary = energyuq.default_params(mach, param_specs=self.param_specs)

        limits = {}
        for k, v in vary.items():
            spec = self.param_specs.get(k)
            if spec is not None and spec.display_bounds is not None:
                low, high = spec.display_bounds(mach)
            else:
                low = int(np.asarray(v.lower).item()) if hasattr(v.lower, "__len__") else int(v.lower)
                high = int(np.asarray(v.upper).item()) if hasattr(v.upper, "__len__") else int(v.upper)

            _, convert = self.get_unit_converter(k, self.units)
            if convert is not None:
                low = convert(low)
                high = convert(high)

            limits[k] = limit(lower=int(low), upper=int(high))

        self.labels = np.array(list(limits.keys()), dtype=str)
        self.values = np.array(list(limits.values()), dtype=limit)
