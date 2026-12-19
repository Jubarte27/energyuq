from collections.abc import Callable
from dataclasses import dataclass, field
from math import sqrt


@dataclass(frozen=True)
class AnalyticalModel:
    """Analytical polynomial over independent discrete uniform inputs with exact Sobol indices."""

    bounds: dict[str, tuple[int, int]]
    weights: dict[str, float]
    quad_weights: dict[str, float] = field(default_factory=dict)
    interactions: tuple[tuple[tuple[str, ...], float], ...] = ()
    offset: float = 1_000_000.0

    def _mean_std(self, name: str) -> tuple[float, float]:
        low, high = self.bounds[name]
        n = high - low + 1
        mean = (low + high) / 2.0
        var = (n * n - 1) / 12.0
        return mean, sqrt(var)

    def _standardized(self, values: dict[str, int]) -> dict[str, float]:
        out: dict[str, float] = {}
        for name in self.bounds:
            mean, std = self._mean_std(name)
            out[name] = (values[name] - mean) / std if std > 0 else 0.0
        return out

    def _quad_basis(self, name: str, z_val: float) -> float:
        low, high = self.bounds[name]
        n = high - low + 1
        if n < 3:
            raise ValueError(f"Quadratic orthonormal basis requires >= 3 discrete values for {name}")
        mean, std = self._mean_std(name)
        ez4 = sum((((x - mean) / std) ** 4) for x in range(low, high + 1)) / n
        return (z_val * z_val - 1.0) / sqrt(ez4 - 1.0)

    def evaluate_float(self, values: dict[str, int]) -> float:
        z = self._standardized(values)
        total = self.offset
        for name, w in self.weights.items():
            total += w * z[name]
        for name, qw in self.quad_weights.items():
            total += qw * self._quad_basis(name, z[name])
        for group, w_u in self.interactions:
            prod = 1.0
            for name in group:
                prod *= z[name]
            total += w_u * prod
        return total

    def evaluate_uj(self, values: dict[str, int]) -> int:
        return int(round(self.evaluate_float(values)))

    @property
    def exact_mean(self) -> float:
        return self.offset

    @property
    def exact_variance(self) -> float:
        return (
            sum(w * w for w in self.weights.values())
            + sum(qw * qw for qw in self.quad_weights.values())
            + sum(w_u * w_u for _, w_u in self.interactions)
        )

    @property
    def exact_std(self) -> float:
        return sqrt(self.exact_variance)

    @property
    def exact_sobols_first(self) -> dict[str, float]:
        var = self.exact_variance
        return {
            name: (self.weights.get(name, 0.0) ** 2 + self.quad_weights.get(name, 0.0) ** 2) / var
            for name in self.bounds
        }

    @property
    def exact_sobol_interactions(self) -> dict[tuple[str, ...], float]:
        var = self.exact_variance
        return {group: (w_u * w_u) / var for group, w_u in self.interactions}

    @property
    def exact_sobols_total(self) -> dict[str, float]:
        first = self.exact_sobols_first
        inter = self.exact_sobol_interactions
        return {
            name: first[name] + sum(val for group, val in inter.items() if name in group)
            for name in self.bounds
        }


def _additive_model(bounds: dict[str, tuple[int, int]]) -> AnalyticalModel:
    return AnalyticalModel(
        bounds=bounds,
        offset=1_000_000.0,
        weights={
            "N_THREADS": 120_000.0,
            "CLK": 90_000.0,
            "PLACES": 45_000.0,
            "BINDING": 30_000.0,
            "BOOST": 60_000.0,
            "NUMA": 25_000.0,
        },
    )


def _bilinear_model(bounds: dict[str, tuple[int, int]]) -> AnalyticalModel:
    return AnalyticalModel(
        bounds=bounds,
        offset=1_000_000.0,
        weights={
            "N_THREADS": 120_000.0,
            "CLK": 90_000.0,
            "PLACES": 45_000.0,
            "BINDING": 30_000.0,
            "BOOST": 60_000.0,
            "NUMA": 25_000.0,
        },
        interactions=((("N_THREADS", "CLK"), 50_000.0),),
    )


def _quadratic_model(bounds: dict[str, tuple[int, int]]) -> AnalyticalModel:
    return AnalyticalModel(
        bounds=bounds,
        offset=1_000_000.0,
        weights={
            "N_THREADS": 100_000.0,
            "CLK": 80_000.0,
            "PLACES": 35_000.0,
            "BINDING": 20_000.0,
            "BOOST": 50_000.0,
            "NUMA": 15_000.0,
        },
        quad_weights={
            "N_THREADS": 70_000.0,
            "CLK": 55_000.0,
        },
        interactions=((("N_THREADS", "CLK"), 40_000.0),),
    )


def _three_way_model(bounds: dict[str, tuple[int, int]]) -> AnalyticalModel:
    return AnalyticalModel(
        bounds=bounds,
        offset=1_000_000.0,
        weights={
            "N_THREADS": 110_000.0,
            "CLK": 85_000.0,
            "PLACES": 30_000.0,
            "BINDING": 20_000.0,
            "BOOST": 65_000.0,
            "NUMA": 15_000.0,
        },
        interactions=(
            (("N_THREADS", "CLK"), 40_000.0),
            (("N_THREADS", "CLK", "BOOST"), 45_000.0),
        ),
    )


VALIDATION_MODELS: dict[str, Callable[[dict[str, tuple[int, int]]], AnalyticalModel]] = {
    "additive": _additive_model,
    "bilinear": _bilinear_model,
    "quadratic": _quadratic_model,
    "three_way": _three_way_model,
}
