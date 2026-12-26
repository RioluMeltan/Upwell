"""Portfolio construction and rebalancing, numpy-only and framework-free.

``optimize`` solves min-variance, max-Sharpe, risk-parity and Black-Litterman
allocations under long-only / weight-bound / sum-to-one constraints. ``rebalance``
turns target weights into a rounded-lot trade list with an estimated cost from
the single :class:`~upwell.domain.quant.costs.CostModel`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from upwell._optional import require
from upwell.domain.core.errors import ConfigError
from upwell.domain.quant.costs import CostModel


def _numpy() -> Any:
    return require("numpy", extra="data")


@dataclass(frozen=True, slots=True)
class PortfolioConstraints:
    """Allocation constraints shared by every optimizer."""

    long_only: bool = True
    min_weight: float | None = None
    max_weight: float | None = None
    sum_to_one: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "long_only": self.long_only,
            "min_weight": self.min_weight,
            "max_weight": self.max_weight,
            "sum_to_one": self.sum_to_one,
        }


def _parse_constraints(
    constraints: PortfolioConstraints | Mapping[str, Any] | None,
    n_assets: int,
) -> tuple[float, float, bool, dict[str, Any]]:
    if constraints is None:
        parsed = PortfolioConstraints()
    elif isinstance(constraints, PortfolioConstraints):
        parsed = constraints
    elif isinstance(constraints, Mapping):
        known = {"long_only", "min_weight", "max_weight", "sum_to_one"}
        unknown = sorted(set(constraints) - known)
        if unknown:
            raise ConfigError(f"unknown constraint key(s): {unknown}")
        parsed = PortfolioConstraints(
            long_only=bool(constraints.get("long_only", True)),
            min_weight=(
                None if constraints.get("min_weight") is None else float(constraints["min_weight"])
            ),
            max_weight=(
                None if constraints.get("max_weight") is None else float(constraints["max_weight"])
            ),
            sum_to_one=bool(constraints.get("sum_to_one", True)),
        )
    else:
        raise ConfigError("constraints have the wrong type; pass a dict or PortfolioConstraints")

    lower = parsed.min_weight
    if lower is None:
        lower = 0.0 if parsed.long_only else -1.0
    if parsed.long_only and lower < 0.0:
        lower = 0.0
    upper = parsed.max_weight
    if upper is None:
        upper = 1.0 if parsed.long_only else 1.0
    if lower <= -1.0 and not parsed.long_only and parsed.min_weight is None:
        lower = -1.0
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError(
            "weight bounds contain NaN or infinity; pass finite lower and upper bounds"
        )
    if lower > upper:
        raise ValueError("min_weight is above max_weight; swap or adjust the bounds")
    if parsed.sum_to_one:
        if n_assets * lower > 1.0 + 1e-12:
            raise ValueError(
                "constraints are infeasible: minimum weights sum above one; lower min_weight values"
            )
        if n_assets * upper < 1.0 - 1e-12:
            raise ValueError(
                "constraints are infeasible: maximum weights sum below one; "
                "raise max_weight or add assets"
            )
    normalised = {
        "long_only": parsed.long_only,
        "min_weight": lower,
        "max_weight": upper,
        "sum_to_one": parsed.sum_to_one,
    }
    return lower, upper, parsed.sum_to_one, normalised


def _project(
    x: Any,
    lower: float,
    upper: float,
    total: float | None,
    numpy: Any,
) -> Any:
    if total is None:
        return numpy.clip(x, lower, upper)
    n = int(x.size)
    if n * lower > total + 1e-12 or n * upper < total - 1e-12:
        raise ValueError("constraints are infeasible; loosen the bounds or change the universe")
    if lower == upper:
        return numpy.full(n, lower, dtype=float)
    low = float(numpy.min(x - upper)) - 1.0
    high = float(numpy.max(x - lower)) + 1.0
    for _ in range(200):
        mid = 0.5 * (low + high)
        value = float(numpy.sum(numpy.clip(x - mid, lower, upper)))
        if value > total:
            low = mid
        else:
            high = mid
    return numpy.clip(x - 0.5 * (low + high), lower, upper)


def _solve_qp(
    q: Any,
    c: Any,
    lower: float,
    upper: float,
    total: float | None,
    numpy: Any,
    *,
    initial: Any | None = None,
    max_iter: int = 20000,
    tol: float = 1e-12,
) -> Any:
    """Minimise 0.5 w'Qw - c'w over box bounds and an optional sum constraint."""
    n = int(c.size)
    if initial is None:
        start = numpy.zeros(n, dtype=float)
        if total is not None:
            start = numpy.full(n, total / n, dtype=float)
    else:
        start = numpy.asarray(initial, dtype=float)
    w = _project(start, lower, upper, total, numpy)
    try:
        lipschitz = float(numpy.max(numpy.abs(numpy.linalg.eigvalsh(q))))
    except Exception:  # pragma: no cover - defensive for unusual numpy builds
        lipschitz = float(numpy.linalg.norm(q, ord="fro"))
    if not math.isfinite(lipschitz) or lipschitz <= 0.0:
        lipschitz = 1.0
    step = 1.0 / lipschitz
    y = w.copy()
    momentum = 1.0
    for _ in range(max_iter):
        grad = q @ y - c
        candidate = _project(y - step * grad, lower, upper, total, numpy)
        diff = candidate - w
        if float(numpy.max(numpy.abs(diff))) < tol:
            w = candidate
            break
        next_momentum = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * momentum * momentum))
        y = candidate + ((momentum - 1.0) / next_momentum) * diff
        momentum = next_momentum
        w = candidate
    return _project(w, lower, upper, total, numpy)


def _parse_returns(
    returns: Any,
    assets: Sequence[str] | None,
    numpy: Any,
) -> tuple[list[str], Any]:
    if isinstance(returns, Mapping):
        if assets is None:
            names = [str(key) for key in returns]
            raw = [numpy.asarray(returns[key], dtype=float) for key in returns]
        else:
            names = [str(asset) for asset in assets]
            missing = [name for name in names if name not in returns]
            if missing:
                raise ValueError(f"returns missing asset(s): {missing}")
            raw = [numpy.asarray(returns[name], dtype=float) for name in names]
        if not names:
            raise ValueError("returns mapping is empty; pass at least one asset series")
        lengths = {int(series.size) for series in raw}
        if len(lengths) != 1:
            raise ValueError(
                "return series have different lengths; "
                "align every series to the same observation count"
            )
        if any(series.ndim != 1 for series in raw):
            raise ValueError(
                "a return series has more than one dimension; pass a 1-D series of returns"
            )
        matrix = numpy.column_stack(raw)
    else:
        arr = numpy.asarray(returns, dtype=float)
        if arr.ndim == 1 and assets is not None and len(assets) == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise ValueError(
                "returns have the wrong shape; pass a mapping or a 2-D observations x assets array"
            )
        if assets is None:
            raise ValueError(
                "optimize received a return matrix without asset names; "
                "pass assets matching its columns"
            )
        names = [str(asset) for asset in assets]
        if arr.shape[1] != len(names):
            raise ValueError(
                "asset list length does not match the return matrix columns; "
                "pass one asset per column"
            )
        matrix = arr
    if matrix.shape[0] < 1:
        raise ValueError("returns have no observations; pass at least one return")
    if not bool(numpy.all(numpy.isfinite(matrix))):
        raise ValueError("returns contain NaN or infinity; clean the series before optimizing")
    return names, matrix


def _cov_matrix(
    raw_cov: Any,
    names: Sequence[str],
    numpy: Any,
) -> Any:
    n = len(names)
    if isinstance(raw_cov, Mapping):
        cov_rows: list[list[float]] = []
        for row_name in names:
            row = raw_cov.get(row_name)
            if not isinstance(row, Mapping):
                raise ValueError(f"covariance missing row {row_name!r}")
            values: list[float] = []
            for name in names:
                if name in row:
                    values.append(float(row[name]))
                else:
                    other = raw_cov.get(name)
                    if isinstance(other, Mapping) and row_name in other:
                        values.append(float(other[row_name]))
                    else:
                        raise ValueError(f"covariance missing entry {row_name}/{name}")
            cov_rows.append(values)
        cov = numpy.asarray(cov_rows, dtype=float)
    else:
        cov = numpy.asarray(raw_cov, dtype=float)
    if cov.shape != (n, n):
        raise ValueError(
            "covariance shape does not match the asset count; pass an n_assets x n_assets matrix"
        )
    if not bool(numpy.all(numpy.isfinite(cov))):
        raise ValueError(
            "covariance contains a non-finite value; remove NaN/infinity before optimizing"
        )
    cov = 0.5 * (cov + cov.T)
    try:
        min_eig = float(numpy.min(numpy.linalg.eigvalsh(cov)))
    except Exception:  # pragma: no cover
        min_eig = 0.0
    if min_eig < -1e-8:
        raise ValueError(
            "covariance matrix is not positive semi-definite; "
            "repair or rebuild it before optimizing"
        )
    return cov


def _parse_vector(
    raw: Any,
    names: Sequence[str],
    numpy: Any,
    *,
    label: str,
) -> Any:
    if isinstance(raw, Mapping):
        missing = [name for name in names if name not in raw]
        if missing:
            raise ValueError(f"{label} missing asset(s): {missing}")
        values = [float(raw[name]) for name in names]
    else:
        values = [float(value) for value in raw]
    if len(values) != len(names):
        raise ValueError(f"{label} length does not match assets")
    arr = numpy.asarray(values, dtype=float)
    if not bool(numpy.all(numpy.isfinite(arr))):
        raise ValueError(f"{label} must be finite")
    return arr


def _max_sharpe_weights(
    expected_excess: Any,
    cov: Any,
    lower: float,
    upper: float,
    total: float | None,
    numpy: Any,
) -> Any:
    if total is None:
        raise ValueError("max_sharpe needs fully invested weights; set sum_to_one=True")
    n = int(expected_excess.size)
    candidates: list[Any] = []
    candidates.append(_project(numpy.full(n, total / n), lower, upper, total, numpy))
    with numpy.errstate(all="ignore"):
        try:
            direct = numpy.linalg.solve(cov, expected_excess)
            if bool(numpy.all(numpy.isfinite(direct))) and float(numpy.sum(direct)) != 0.0:
                direct = direct * (total / float(numpy.sum(direct)))
                candidates.append(_project(direct, lower, upper, total, numpy))
        except Exception:
            pass
    zero_c = numpy.zeros(n, dtype=float)
    min_var = _solve_qp(2.0 * cov, zero_c, lower, upper, total, numpy)
    candidates.append(min_var)

    try:
        spectral = float(numpy.max(numpy.abs(numpy.linalg.eigvalsh(cov))))
    except Exception:  # pragma: no cover
        spectral = float(numpy.linalg.norm(cov, ord="fro"))
    if not math.isfinite(spectral) or spectral <= 0.0:
        raise ValueError(
            "covariance is all zeros so max_sharpe cannot be computed; "
            "provide a non-zero covariance or use another method"
        )
    base_step = 1.0 / spectral

    def sharpe_of(weights: Any) -> tuple[float, float, Any]:
        var = float(weights @ cov @ weights)
        if var <= 0.0 or not math.isfinite(var):
            return -math.inf, 0.0, numpy.zeros(n, dtype=float)
        vol = math.sqrt(var)
        cov_w = cov @ weights
        ratio = float(expected_excess @ weights) / vol
        return ratio, vol, cov_w

    best_w = candidates[0]
    best_ratio = -math.inf
    for start in candidates:
        w = _project(numpy.asarray(start, dtype=float), lower, upper, total, numpy)
        ratio, vol, cov_w = sharpe_of(w)
        if not math.isfinite(ratio):
            continue
        step = base_step
        for _ in range(5000):
            if vol <= 0.0:
                break
            grad = expected_excess / vol - (float(expected_excess @ w) / (vol**3)) * cov_w
            accepted = False
            for _ in range(60):
                candidate = _project(w + step * grad, lower, upper, total, numpy)
                new_ratio, new_vol, new_cov_w = sharpe_of(candidate)
                if new_ratio > ratio + 1e-15:
                    change = float(numpy.max(numpy.abs(candidate - w)))
                    w, ratio, vol, cov_w = candidate, new_ratio, new_vol, new_cov_w
                    step = min(step * 1.5, 1e6)
                    accepted = True
                    if change < 1e-13:
                        break
                    break
                step *= 0.5
            if not accepted or step < 1e-16:
                break
            if float(numpy.max(numpy.abs(step * grad))) < 1e-14:
                break
        if ratio > best_ratio:
            best_w, best_ratio = w, ratio
    return _project(best_w, lower, upper, total, numpy)


def _risk_parity_weights(
    cov: Any,
    lower: float,
    upper: float,
    total: float | None,
    numpy: Any,
) -> Any:
    n = int(cov.shape[0])
    diagonal = numpy.diag(cov)
    if bool(numpy.any(diagonal <= 0.0)):
        raise ValueError("risk_parity needs positive variances; remove zero-variance assets")
    scale = 1.0 / numpy.sqrt(diagonal)
    w = scale / float(numpy.sum(scale))
    budget = numpy.full(n, 1.0 / n, dtype=float)

    def objective(weights: Any) -> float:
        with numpy.errstate(all="ignore"):
            value = 0.5 * float(weights @ cov @ weights) - float(
                numpy.sum(budget * numpy.log(weights))
            )
        return value

    for _ in range(200):
        grad = cov @ w - budget / w
        if float(numpy.max(numpy.abs(grad))) < 1e-12:
            break
        hessian = cov + numpy.diag(budget / (w * w))
        try:
            direction = numpy.linalg.solve(hessian, -grad)
        except Exception:
            direction = -grad
        if float(direction @ grad) >= 0.0:
            direction = -grad
        step = 1.0
        current = objective(w)
        while step > 1e-15:
            candidate = w + step * direction
            if bool(numpy.all(candidate > 0.0)):
                value = objective(candidate)
                if math.isfinite(value) and value <= current + 1e-4 * step * float(
                    grad @ direction
                ):
                    w = candidate
                    break
            step *= 0.5
        else:
            break
        if float(numpy.max(numpy.abs(step * direction))) < 1e-13:
            break
    if not bool(numpy.all(numpy.isfinite(w))) or bool(numpy.any(w <= 0.0)):
        raise ValueError(
            "risk_parity did not converge to positive weights; "
            "relax constraints or rescale the covariance"
        )

    if total is not None:
        desired = _capped_weights(w, total, lower, upper, numpy)
        return desired
    return _project(w, lower, upper, None, numpy)


def _capped_weights(
    raw: Any,
    total: float,
    lower: float,
    upper: float,
    numpy: Any,
) -> Any:
    weights = raw * (total / float(numpy.sum(raw)))
    for _ in range(100):
        clipped = numpy.clip(weights, lower, upper)
        if float(numpy.max(numpy.abs(clipped - weights))) < 1e-14:
            return clipped
        free = (weights > lower) & (weights < upper)
        fixed = ~free
        remaining = total - float(numpy.sum(clipped[fixed]))
        free_weight = float(numpy.sum(weights[free]))
        if not bool(numpy.any(free)) or free_weight <= 0.0:
            if float(numpy.max(numpy.abs(clipped - weights))) > 1e-10:
                raise ValueError(
                    "constraints are infeasible for risk_parity weights; loosen the weight bounds"
                )
            return clipped
        weights = clipped.copy()
        weights[free] = clipped[free] + (weights[free] / free_weight) * (
            remaining - float(numpy.sum(clipped[free]))
        )
    return _project(weights, lower, upper, total, numpy)


def _parse_views(
    views: Any,
    names: Sequence[str],
    cov: Any,
    tau: float,
    numpy: Any,
) -> tuple[Any, Any, Any, int]:
    n = len(names)
    if views is None:
        return (
            numpy.zeros((0, n), dtype=float),
            numpy.zeros(0, dtype=float),
            numpy.zeros((0, 0), dtype=float),
            0,
        )
    tau_cov = tau * cov
    if (
        isinstance(views, Mapping)
        and ("p" in views or "P" in views)
        and ("q" in views or "Q" in views)
    ):
        raw_p = views.get("p", views.get("P"))
        raw_q = views.get("q", views.get("Q"))
        if isinstance(raw_p, Mapping):
            single_row = [float(raw_p.get(name, 0.0)) for name in names]
            p = numpy.asarray([single_row], dtype=float)
        else:
            p = numpy.asarray(raw_p, dtype=float)
            if p.ndim == 1:
                p = p.reshape(1, -1)
        if p.ndim != 2 or p.shape[1] != n:
            raise ValueError(
                "view loading matrix P has the wrong shape; pass a k x n_assets matrix"
            )
        q = numpy.asarray(raw_q, dtype=float).reshape(-1)
        if q.size != p.shape[0]:
            raise ValueError(
                "views Q length does not match the view count; pass one expected return per view"
            )
        raw_omega = views.get("omega", views.get("Omega"))
        if raw_omega is None:
            base = p @ tau_cov @ p.T
            omega = numpy.diag(numpy.diag(base))
        else:
            omega = numpy.asarray(raw_omega, dtype=float)
            if omega.ndim == 0:
                omega = numpy.eye(p.shape[0]) * float(omega)
            elif omega.ndim == 1:
                omega = numpy.diag(omega)
        if omega.shape != (p.shape[0], p.shape[0]):
            raise ValueError("omega shape does not match the number of views; pass a k x k matrix")
        omega = 0.5 * (omega + omega.T)
        if not bool(numpy.all(numpy.isfinite(omega))) or bool(numpy.any(numpy.diag(omega) <= 0.0)):
            raise ValueError(
                "omega has a non-finite value or non-positive diagonal; "
                "provide positive finite entries"
            )
        if not bool(numpy.all(numpy.isfinite(p))) or not bool(numpy.all(numpy.isfinite(q))):
            raise ValueError("views contain NaN or infinity; pass finite expected returns")
        return p, q, omega, int(p.shape[0])

    if isinstance(views, Mapping):
        raw_views = [views]
    elif isinstance(views, Sequence) and not isinstance(views, (str, bytes)):
        raw_views = list(views)
    else:
        raise ValueError("views have the wrong shape; pass a mapping, a view list, or P/Q/omega")
    rows: list[list[float]] = []
    q_values: list[float] = []
    omega_values: list[float] = []
    for index, view in enumerate(raw_views):
        if not isinstance(view, Mapping):
            raise ValueError(f"view {index} must be a mapping")
        loading = view.get("assets", view.get("p", view.get("weights")))
        if loading is None:
            raise ValueError(f"view {index} needs 'assets' loadings")
        if isinstance(loading, Mapping):
            row = [float(loading.get(name, 0.0)) for name in names]
        else:
            row = [float(value) for value in loading]
        if len(row) != n:
            raise ValueError(f"view {index} loading length does not match assets")
        if "q" in view:
            q_value = float(view["q"])
        elif "expected_return" in view:
            q_value = float(view["expected_return"])
        elif "return" in view:
            q_value = float(view["return"])
        else:
            raise ValueError(f"view {index} needs a 'q' or expected_return value")
        p_row = numpy.asarray(row, dtype=float)
        base_variance = float(p_row @ tau_cov @ p_row)
        if base_variance <= 0.0:
            base_variance = 1e-8
        if "omega" in view and view["omega"] is not None:
            omega_value = float(view["omega"])
        elif "confidence" in view and view["confidence"] is not None:
            confidence = float(view["confidence"])
            if not 0.0 < confidence <= 1.0:
                raise ValueError(
                    "view confidence is outside (0, 1]; pass a value greater than 0 up to 1"
                )
            omega_value = base_variance / confidence
        else:
            omega_value = base_variance
        if not math.isfinite(omega_value) or omega_value <= 0.0:
            raise ValueError(f"view {index} omega must be positive")
        rows.append(row)
        q_values.append(q_value)
        omega_values.append(omega_value)
    if not rows:
        return (
            numpy.zeros((0, n), dtype=float),
            numpy.zeros(0, dtype=float),
            numpy.zeros((0, 0), dtype=float),
            0,
        )
    p = numpy.asarray(rows, dtype=float)
    q = numpy.asarray(q_values, dtype=float)
    omega = numpy.diag(numpy.asarray(omega_values, dtype=float))
    if not bool(numpy.all(numpy.isfinite(q))):
        raise ValueError("views contain NaN or infinity; pass finite expected returns")
    return p, q, omega, int(p.shape[0])


def _black_litterman(
    cov: Any,
    market_weights: Any,
    p: Any,
    q: Any,
    omega: Any,
    *,
    tau: float,
    delta: float,
    numpy: Any,
) -> tuple[Any, Any, Any]:
    market = numpy.asarray(market_weights, dtype=float)
    total = float(numpy.sum(market))
    if not math.isfinite(total) or total == 0.0:
        raise ValueError("market weights sum to zero; provide weights that sum to a positive value")
    market = market / total
    prior = delta * (cov @ market)
    tau_cov = tau * cov
    if p.shape[0] == 0:
        posterior_mean = prior.copy()
        posterior_cov = cov + tau_cov
        return prior, posterior_mean, posterior_cov
    middle = p @ tau_cov @ p.T + omega
    try:
        adjustment = tau_cov @ p.T @ numpy.linalg.inv(middle)
    except Exception as exc:  # pragma: no cover - singular omega edge
        raise ValueError(
            "views omega matrix is singular; make it positive and invertible or omit omega"
        ) from exc
    posterior_mean = prior + adjustment @ (q - p @ prior)
    posterior_cov = cov + tau_cov - adjustment @ p @ tau_cov
    posterior_cov = 0.5 * (posterior_cov + posterior_cov.T)
    return prior, posterior_mean, posterior_cov


def optimize(
    returns: Any = None,
    method: str = "min_var",
    *,
    assets: Sequence[str] | None = None,
    constraints: PortfolioConstraints | Mapping[str, Any] | None = None,
    views: Any = None,
    cov: Any = None,
    expected_returns: Any = None,
    risk_free: float = 0.0,
    periods_per_year: int = 252,
    market_weights: Any = None,
    tau: float = 0.05,
    delta: float = 2.5,
    risk_aversion: float | None = None,
) -> dict[str, Any]:
    """Optimise portfolio weights and return them with ex-ante risk."""
    methods = {"min_var", "max_sharpe", "risk_parity", "black_litterman"}
    if method not in methods:
        raise ConfigError(f"unknown optimize method {method!r}; choose from {sorted(methods)}")
    if periods_per_year <= 0:
        raise ValueError(
            "periods_per_year is not positive; pass 252, 365 or another positive count"
        )
    if tau <= 0.0:
        raise ValueError("tau is not positive; pass a positive blending value")
    if returns is None and cov is None:
        raise ValueError("optimize has no inputs; pass returns or a covariance matrix")
    numpy = _numpy()

    matrix = None
    names: list[str]
    if returns is not None:
        names, matrix = _parse_returns(returns, assets, numpy)
    else:
        if assets is None:
            raise ValueError(
                "optimize was given covariance without assets; "
                "pass assets so rows and columns can be named"
            )
        names = [str(asset) for asset in assets]
        if not names:
            raise ValueError("asset list is empty; pass at least one asset name")
    n = len(names)

    if cov is None:
        assert matrix is not None
        if matrix.shape[0] > 1:
            sample_cov = numpy.atleast_2d(numpy.cov(matrix, rowvar=False, ddof=1))
        else:
            sample_cov = numpy.zeros((n, n), dtype=float)
        sample_cov = 0.5 * (sample_cov + sample_cov.T)
    else:
        sample_cov = _cov_matrix(cov, names, numpy)
    sample_cov = _cov_matrix(sample_cov, names, numpy)

    has_mu = expected_returns is not None or matrix is not None
    if expected_returns is not None:
        mu = _parse_vector(expected_returns, names, numpy, label="expected_returns")
    elif matrix is not None:
        mu = numpy.mean(matrix, axis=0)
    else:
        mu = numpy.zeros(n, dtype=float)

    lower, upper, sum_to_one, constraint_summary = _parse_constraints(constraints, n)
    total = 1.0 if sum_to_one else None
    diagnostics: dict[str, Any] = {}
    expected_for_risk = mu
    covariance_for_risk = sample_cov

    if method == "min_var":
        zero = numpy.zeros(n, dtype=float)
        weights = _solve_qp(2.0 * sample_cov, zero, lower, upper, total, numpy)
    elif method == "max_sharpe":
        if not has_mu:
            raise ValueError(
                "max_sharpe has no return estimates; pass expected_returns or a returns series"
            )
        expected_excess = mu - risk_free / periods_per_year
        weights = _max_sharpe_weights(expected_excess, sample_cov, lower, upper, total, numpy)
    elif method == "risk_parity":
        if not sum_to_one:
            raise ValueError("risk_parity needs fully invested weights; set sum_to_one=True")
        weights = _risk_parity_weights(sample_cov, lower, upper, total, numpy)
    else:  # black_litterman
        if market_weights is None:
            market = numpy.full(n, 1.0 / n, dtype=float)
        elif isinstance(market_weights, Mapping):
            market = _parse_vector(market_weights, names, numpy, label="market_weights")
        else:
            market = _parse_vector(market_weights, names, numpy, label="market_weights")
        p, q, omega, n_views = _parse_views(views, names, sample_cov, tau, numpy)
        delta_value = float(risk_aversion) if risk_aversion is not None else float(delta)
        if delta_value <= 0.0:
            raise ValueError("risk_aversion/delta is not positive; pass a value above zero")
        prior, posterior_mean, posterior_cov = _black_litterman(
            sample_cov,
            market,
            p,
            q,
            omega,
            tau=tau,
            delta=delta_value,
            numpy=numpy,
        )
        weights = _max_sharpe_weights(
            posterior_mean - risk_free / periods_per_year,
            posterior_cov,
            lower,
            upper,
            total,
            numpy,
        )
        expected_for_risk = posterior_mean
        covariance_for_risk = sample_cov
        diagnostics = {
            "n_views": n_views,
            "prior_returns": {name: float(prior[i]) for i, name in enumerate(names)},
            "posterior_returns": {name: float(posterior_mean[i]) for i, name in enumerate(names)},
            "tau": float(tau),
            "delta": delta_value,
            "posterior_volatility_ann": float(
                math.sqrt(max(float(weights @ posterior_cov @ weights), 0.0) * periods_per_year)
            ),
        }

    weights = numpy.asarray(weights, dtype=float)
    weights = numpy.where(numpy.abs(weights) < 1e-15, 0.0, weights)
    if total is not None:
        weights = weights * (total / float(numpy.sum(weights)))

    variance = max(float(weights @ covariance_for_risk @ weights), 0.0)
    volatility = math.sqrt(variance)
    expected_period = float(expected_for_risk @ weights)
    expected_ann = expected_period * periods_per_year
    volatility_ann = volatility * math.sqrt(periods_per_year)
    rf_period = risk_free / periods_per_year
    sharpe = (
        (expected_period - rf_period) / volatility
        if volatility > 0.0 and math.isfinite(volatility)
        else None
    )
    cov_w = covariance_for_risk @ weights
    contribution = weights * cov_w
    contribution_pct = contribution / variance if variance > 0.0 else numpy.zeros(n, dtype=float)

    return {
        "method": method,
        "assets": names,
        "weights": {name: float(weights[i]) for i, name in enumerate(names)},
        "weights_vector": [float(value) for value in weights],
        "constraints": constraint_summary,
        "ex_ante": {
            "expected_return": expected_period,
            "volatility": volatility,
            "variance": variance,
            "expected_return_ann": expected_ann,
            "volatility_ann": volatility_ann,
            "sharpe": None if sharpe is None else float(sharpe),
            "risk_contribution": {name: float(contribution[i]) for i, name in enumerate(names)},
            "risk_contribution_pct": {
                name: float(contribution_pct[i]) for i, name in enumerate(names)
            },
        },
        "diagnostics": diagnostics,
    }


def rebalance(
    weights: Mapping[str, float],
    positions: Mapping[str, Any],
    lots: Mapping[str, float] | float | None = None,
    drift_band: float = 0.0,
    costs: CostModel | Mapping[str, Any] | None = None,
    *,
    prices: Mapping[str, float] | None = None,
    equity: float | None = None,
    adv: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Turn target weights into a lot-rounded trade list with estimated cost.

    ``positions`` maps each symbol to its current share quantity (or a mapping
    with ``qty``/``quantity`` and optionally ``price``). ``equity`` is the
    portfolio value used to convert weights to target shares; when omitted the
    current net market value is used (or gross, or 1.0 when flat).
    """
    if not isinstance(weights, Mapping):
        raise ValueError("weights are not a mapping; pass {symbol: target_weight}")
    if not isinstance(positions, Mapping):
        raise ValueError("positions have the wrong shape; pass {symbol: quantity}")
    if drift_band < 0.0 or not math.isfinite(drift_band):
        raise ValueError(
            "drift_band is not a non-negative finite number; pass 0 or a positive float"
        )
    if costs is None:
        cost_model = CostModel()
    elif isinstance(costs, CostModel):
        cost_model = costs
    elif isinstance(costs, Mapping):
        cost_model = CostModel.from_dict(dict(costs))
    else:
        raise ValueError("costs have the wrong type; pass a CostModel or a dict of cost fields")

    price_map = {str(key): float(value) for key, value in (prices or {}).items()}
    quantity_map: dict[str, float] = {}
    for symbol, position in positions.items():
        key = str(symbol)
        if isinstance(position, Mapping):
            raw_qty = position.get("qty", position.get("quantity", 0.0))
            quantity_map[key] = float(raw_qty)
            if "price" in position and key not in price_map:
                price_map[key] = float(position["price"])
        else:
            quantity_map[key] = float(position)
    for symbol in weights:
        key = str(symbol)
        quantity_map.setdefault(key, 0.0)
        price_map.setdefault(key, 1.0)
    for key in quantity_map:
        price_map.setdefault(key, 1.0)
    for name, price in price_map.items():
        if not math.isfinite(price) or price <= 0.0:
            raise ValueError(f"price for {name!r} must be positive and finite")

    if equity is None:
        net = sum(quantity_map.get(key, 0.0) * price_map.get(key, 1.0) for key in quantity_map)
        gross = sum(
            abs(quantity_map.get(key, 0.0) * price_map.get(key, 1.0)) for key in quantity_map
        )
        initial_equity = net if net > 1e-12 else (gross if gross > 1e-12 else 1.0)
    else:
        initial_equity = float(equity)
    if initial_equity <= 0.0 or not math.isfinite(initial_equity):
        raise ValueError("equity is not positive and finite; pass a positive finite account value")

    symbols = list(dict.fromkeys([*(str(key) for key in weights), *quantity_map.keys()]))
    trades: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    total_cost = 0.0
    total_notional = 0.0
    total_gross_cost_bps = 0.0

    for symbol in symbols:
        target_weight = float(weights.get(symbol, 0.0))
        if not math.isfinite(target_weight):
            raise ValueError(f"target weight for {symbol!r} must be finite")
        price = price_map.get(symbol, 1.0)
        current_qty = quantity_map.get(symbol, 0.0)
        current_weight = current_qty * price / initial_equity
        drift = abs(current_weight - target_weight)
        if drift <= drift_band + 1e-12:
            if drift > 0.0:
                skipped.append({"symbol": symbol, "reason": "within_drift_band", "drift": drift})
            continue
        target_qty = target_weight * initial_equity / price
        raw_trade = target_qty - current_qty
        if isinstance(lots, Mapping):
            lot = float(lots.get(symbol, lots.get("*", 1.0)))
        elif lots is None:
            lot = 1.0
        else:
            lot = float(lots)
        if not math.isfinite(lot) or lot <= 0.0:
            raise ValueError(f"lot size for {symbol!r} must be positive and finite")
        raw_lots = raw_trade / lot
        lots_count = math.floor(raw_lots + 0.5) if raw_lots >= 0.0 else -math.floor(-raw_lots + 0.5)
        if lots_count == 0:
            skipped.append({"symbol": symbol, "reason": "rounds_to_zero_lots", "drift": drift})
            continue
        quantity = abs(float(lots_count)) * lot
        side = "buy" if lots_count > 0 else "sell"
        notional = quantity * price
        if cost_model.min_ticket > 0.0 and notional < cost_model.min_ticket:
            skipped.append({"symbol": symbol, "reason": "below_min_ticket", "drift": drift})
            continue
        adv_value = None if adv is None else adv.get(symbol)
        bps = cost_model.cost_bps(side, notional=notional, adv=adv_value)
        estimated_cost = notional * bps / 10_000.0
        total_cost += estimated_cost
        total_notional += notional
        total_gross_cost_bps += notional * bps
        trades.append(
            {
                "symbol": symbol,
                "side": side,
                "qty": float(quantity),
                "lots": float(abs(lots_count)),
                "lot_size": float(lot),
                "price": float(price),
                "notional": float(notional),
                "current_weight": float(current_weight),
                "target_weight": float(target_weight),
                "drift": float(drift),
                "cost_bps": float(bps),
                "estimated_cost": float(estimated_cost),
            }
        )

    weighted_bps = total_gross_cost_bps / total_notional if total_notional > 0.0 else 0.0
    return {
        "trades": trades,
        "skipped": skipped,
        "n_trades": len(trades),
        "estimated_cost": float(total_cost),
        "traded_notional": float(total_notional),
        "cost_bps": float(weighted_bps),
        "drift_band": float(drift_band),
        "equity": float(initial_equity),
        "cost_model": cost_model.summary(),
    }
