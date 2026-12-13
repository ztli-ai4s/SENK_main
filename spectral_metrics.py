"""Comparison of harmonic sticks and internal modes on a common geometry."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve


def _weighted_vectors(modes, masses, count):
    m = np.asarray(masses, dtype=float)
    u = np.asarray(modes)
    if m.ndim != 1 or not (np.isfinite(m).all() and (m > 0).all()):
        raise ValueError("Expected a positive mass per atom")
    if u.shape != (count, m.size, 3):
        raise ValueError("Expected Cartesian displacements [modes, atoms, 3]")
    v = (u * np.sqrt(m)[None, :, None]).reshape(count, m.size * 3)
    norm = np.linalg.norm(v, axis=1)
    if not np.isfinite(norm).all() or (norm < 1e-12).any():
        raise ValueError("Invalid normal modes")
    return v / norm[:, None]


def match_modes(ref_freq, ref_modes, pred_freq, pred_modes, masses, pred_masses=None):
    """Return paired indices into the original arrays and eligible reference indices.

    Use identical atom ordering and a common Cartesian frame. Frequencies are
    unscaled, in cm^-1. The displacements are Cartesian, not mass weighted.
    """
    rf, pf = map(np.asarray, (ref_freq, pred_freq))
    if any(f.ndim != 1 or not np.isfinite(f).all() for f in (rf, pf)):
        raise ValueError("Expected finite frequency vectors")
    vr = _weighted_vectors(ref_modes, masses, len(rf))
    vp = _weighted_vectors(pred_modes, masses if pred_masses is None else pred_masses, len(pf))
    ri = np.flatnonzero((rf >= 1) & (rf < 4000))
    pi = np.flatnonzero((pf >= 1) & (pf < 4000))
    overlap = np.abs(vr[ri] @ vp[pi].T)
    valid = overlap >= 0.5
    # Maximize the number of accepted pairs, then their total overlap.
    ii, jj = linear_sum_assignment(np.where(valid, -min(overlap.shape) - 1 - overlap, 0.0))
    keep = valid[ii, jj]
    return ri[ii[keep]], pi[jj[keep]], ri


def common_modes(*matches):
    """Align two or more match_modes results to the same reference indices."""
    if not matches:
        raise ValueError("Supply at least one stage")
    shared = matches[0][2]
    maps = []
    for ref, pred, eligible in matches:
        if not np.array_equal(eligible, matches[0][2]):
            raise ValueError("Stages must share the same eligible reference modes")
        shared = np.intersect1d(shared, ref)
        maps.append(dict(zip(ref, pred)))
    return shared, [np.array([m[i] for i in shared], dtype=int) for m in maps]


_GRID = np.arange(100., 4001.)
_SIGMA = 12 / np.sqrt(8 * np.log(2))
_WIDTH = int(np.ceil(10 * _SIGMA))
_OFFSETS = np.arange(-_WIDTH, _WIDTH + 1)
_SMOOTHING = np.exp(-0.5 * (np.arange(1 - len(_GRID), len(_GRID)) / 15.) ** 2)


def _sis15_probability(freq, intensity):
    f, y = (np.asarray(x, dtype=float) for x in (freq, intensity))
    if f.ndim != 1 or f.shape != y.shape or not np.isfinite(f).all():
        raise ValueError("Expected a finite frequency for every stick")
    positive = f > 0
    f, y = f[positive], y[positive]
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Intensities must be finite and nonnegative")
    centers = f - _GRID[0]
    idx = np.rint(centers).astype(int)[:, None] + _OFFSETS
    valid = (idx >= 0) & (idx < len(_GRID))
    kernels = np.exp(-0.5 * ((idx - centers[:, None]) / _SIGMA) ** 2)
    curve = np.bincount(idx[valid], (kernels * y[:, None])[valid], minlength=len(_GRID))
    if not np.isfinite(curve).all() or curve.max() <= 0:
        raise ValueError("No positive spectrum on the comparison grid")
    curve = np.clip(curve / curve.max(), 1e-7, 1.)
    smooth = fftconvolve(curve, _SMOOTHING, mode="same")
    return smooth / smooth.sum()


def sis15(ref_freq, ref_intensity, pred_freq, pred_intensity):
    """SIS15 on all positive sticks, independent of the one-to-one mode match.

    Grid 100 to 4000 cm^-1 in unit steps, Gaussian FWHM 12 cm^-1 and
    Gaussian smoothing with standard deviation 15 cm^-1.
    """
    p = _sis15_probability(ref_freq, ref_intensity)
    q = _sis15_probability(pred_freq, pred_intensity)
    return float(1 / (1 + np.sum((p - q) * np.log(p / q))))
