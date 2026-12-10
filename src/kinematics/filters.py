"""Adaptive One-Euro Filter and Savitzky-Golay kinematic derivative estimators."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.signal import savgol_filter

from config import (
    ONE_EURO_BETA,
    ONE_EURO_D_CUTOFF,
    ONE_EURO_MIN_CUTOFF,
    SAVGOL_POLYORDER,
    SAVGOL_WINDOW,
)


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * max(dt, 1e-4)
    return r / (r + 1.0)


def _exponential_smoothing(alpha: float, x: np.ndarray, x_prev: np.ndarray) -> np.ndarray:
    return alpha * x + (1.0 - alpha) * x_prev


class OneEuroFilter:
    """Vectorized adaptive One-Euro Filter for scalar or N-D coordinate signals."""

    def __init__(
        self,
        min_cutoff: float = ONE_EURO_MIN_CUTOFF,
        beta: float = ONE_EURO_BETA,
        d_cutoff: float = ONE_EURO_D_CUTOFF,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        """Reset filter state."""
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def __call__(self, x: np.ndarray | float, timestamp_s: float) -> np.ndarray:
        """Filter incoming sample `x` at timestamp `timestamp_s`."""
        x_arr = np.asarray(x, dtype=np.float64)
        if self._x_prev is None or self._t_prev is None or self._dx_prev is None:
            self._x_prev = x_arr.copy()
            self._dx_prev = np.zeros_like(x_arr)
            self._t_prev = float(timestamp_s)
            return x_arr.copy()

        dt = max(float(timestamp_s) - self._t_prev, 1e-4)
        self._t_prev = float(timestamp_s)

        # Estimate derivative and smooth it
        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (x_arr - self._x_prev) / dt
        dx_hat = _exponential_smoothing(a_d, dx, self._dx_prev)

        # Adaptive cutoff frequency scales with signal speed
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        r = 2.0 * math.pi * cutoff * dt
        alpha = r / (r + 1.0)
        x_hat = alpha * x_arr + (1.0 - alpha) * self._x_prev

        self._x_prev = x_hat.copy()
        self._dx_prev = dx_hat.copy()
        return x_hat


def compute_kinematic_derivatives(
    angles_deg: np.ndarray | list[float],
    dt_s: float,
    window_length: int = SAVGOL_WINDOW,
    polyorder: int = SAVGOL_POLYORDER,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Savitzky-Golay smoothed angle, omega, alpha, and normalized jerk.

    Returns:
        Tuple of (theta_smooth, omega_deg_s, alpha_deg_s2, jerk_deg_s3).
    """
    arr = np.asarray(angles_deg, dtype=np.float64)
    n = len(arr)
    dt = max(float(dt_s), 1e-4)

    if n < 5:
        omega = np.gradient(arr, dt) if n >= 2 else np.zeros_like(arr)
        alpha = np.gradient(omega, dt) if n >= 2 else np.zeros_like(arr)
        jerk = np.gradient(alpha, dt) if n >= 2 else np.zeros_like(arr)
        return arr.copy(), omega, alpha, jerk

    win = min(window_length, n if n % 2 == 1 else n - 1)
    win = max(5, win)
    poly = min(polyorder, win - 1)

    theta_smooth = savgol_filter(arr, window_length=win, polyorder=poly, deriv=0, delta=dt)
    omega = savgol_filter(arr, window_length=win, polyorder=poly, deriv=1, delta=dt)
    alpha = savgol_filter(arr, window_length=win, polyorder=poly, deriv=2, delta=dt)
    jerk = savgol_filter(arr, window_length=win, polyorder=poly, deriv=3, delta=dt)
    return theta_smooth, omega, alpha, jerk


def normalized_jerk_score(jerk_series: np.ndarray, duration_s: float, rom_deg: float) -> float:
    """Compute dimensionless log-dimensionless jerk smoothness metric (lower is smoother)."""
    if len(jerk_series) < 3 or duration_s <= 1e-4 or rom_deg <= 1e-3:
        return 0.0
    integral_sq = float(np.trapezoid(jerk_series ** 2, dx=duration_s / max(len(jerk_series) - 1, 1)))
    nj = math.sqrt(0.5 * integral_sq * (duration_s ** 5) / (rom_deg ** 2))
    return float(min(nj, 10_000.0))
