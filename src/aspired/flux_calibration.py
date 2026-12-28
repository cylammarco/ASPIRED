#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""For Flux Calibration"""

import datetime
import difflib
import json
import logging
import os
from importlib.resources import files
from typing import Callable, Union

import numpy as np
from numpy.polynomial import chebyshev
from scipy import interpolate as itp
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import minimize_scalar
from spectresc import spectres

from .plotting import FigureSpec, Panel, Trace, build_figure, finalise_figure
from .spectrum_oneD import SpectrumOneD, _strip_known_extension

base_dir = os.path.dirname(__file__)

__all__ = ["StandardLibrary", "FluxCalibration"]


def _sort_standard_arrays(
    wave: np.ndarray,
    fluxmag: np.ndarray,
    bandpass: np.ndarray = None,
):
    """Ensure standard wavelength, flux/mag, and bandpass are sorted."""
    wave = np.asarray(wave, dtype=float).ravel()
    fluxmag = np.asarray(fluxmag, dtype=float).ravel()
    if bandpass is not None:
        bandpass = np.asarray(bandpass, dtype=float).ravel()
        if bandpass.size != wave.size:
            bandpass = None
    if wave.size > 1 and np.any(np.diff(wave) < 0.0):
        order = np.argsort(wave, kind="mergesort")
        wave = wave[order]
        fluxmag = fluxmag[order]
        if bandpass is not None:
            bandpass = bandpass[order]
    return wave, fluxmag, bandpass


def _compute_bin_edges(wave: np.ndarray) -> np.ndarray:
    """Compute midpoint bin edges for a sorted 1-D wavelength array."""
    w = np.asarray(wave, dtype=float)
    edges = np.empty(w.size + 1, dtype=float)
    if w.size == 0:
        return edges
    if w.size == 1:
        edges[0] = w[0] - 0.5
        edges[1] = w[0] + 0.5
        return edges
    edges[1:-1] = 0.5 * (w[:-1] + w[1:])
    edges[0] = w[0] - 0.5 * (w[1] - w[0])
    edges[-1] = w[-1] + 0.5 * (w[-1] - w[-2])
    return edges


def _deduplicate_sorted(
    wave: np.ndarray,
    values: np.ndarray,
    errors: np.ndarray = None,
    extra: np.ndarray = None,
):
    """Merge duplicate wavelengths in sorted arrays by averaging."""
    if wave.size <= 1 or not np.any(np.diff(wave) == 0.0):
        return wave, values, errors, extra
    uniq, inv = np.unique(wave, return_inverse=True)
    counts = np.bincount(inv).astype(float)
    vals_u = np.bincount(inv, weights=values) / counts
    errs_u = None
    if errors is not None:
        errs_u = np.sqrt(np.bincount(inv, weights=errors * errors)) / counts
    extra_u = None
    if extra is not None:
        extra_u = np.bincount(inv, weights=extra) / counts
    return uniq, vals_u, errs_u, extra_u


def _clean_and_sort_obs(
    wave: np.ndarray,
    count: np.ndarray,
    count_err: np.ndarray = None,
):
    """Copy, validate, sort ascending, and deduplicate observed arrays."""
    w = np.array(wave, dtype=float, copy=True).ravel()
    c = np.array(count, dtype=float, copy=True).ravel()
    err = None
    if count_err is not None:
        e_arr = np.asarray(count_err, dtype=float)
        if e_arr.ndim > 0 and e_arr.size == w.size:
            err = np.array(e_arr, dtype=float, copy=True).ravel()

    finite_w = np.isfinite(w)
    w = w[finite_w]
    c = c[finite_w]
    if err is not None:
        err = err[finite_w]

    if w.size > 1 and np.any(np.diff(w) < 0.0):
        order = np.argsort(w, kind="mergesort")
        w = w[order]
        c = c[order]
        if err is not None:
            err = err[order]

    w, c, err, _ = _deduplicate_sorted(w, c, err)
    return w, c, err


def _normalize_mask_ranges(mask_range):
    """Normalize mask_range into a list of (lo, hi) float tuples."""
    if mask_range is None:
        return []
    arr = np.asarray(mask_range, dtype=float)
    if arr.size == 0:
        return []
    if arr.ndim == 1:
        if arr.size != 2:
            return []
        lo, hi = float(arr[0]), float(arr[1])
        return [(min(lo, hi), max(lo, hi))]
    ranges = []
    for pair in arr:
        if len(pair) == 2 and np.all(np.isfinite(pair)):
            lo, hi = float(pair[0]), float(pair[1])
            ranges.append((min(lo, hi), max(lo, hi)))
    return ranges


def _build_mask_valid(
    wave: np.ndarray,
    count: np.ndarray,
    mask_range,
    logger: logging.Logger = None,
) -> np.ndarray:
    """Return boolean mask of valid positive unmasked observed pixels."""
    base_valid = np.isfinite(wave) & np.isfinite(count) & (count > 0.0)
    valid = base_valid.copy()
    for lo, hi in _normalize_mask_ranges(mask_range):
        valid &= ~((wave >= lo) & (wave <= hi))

    if not np.any(valid) and np.any(base_valid):
        if logger is not None:
            logger.warning(
                "mask_range excluded all valid pixels; falling back to "
                "unmasked positive pixels."
            )
        return base_valid
    return valid


def _integrate_bandpasses(
    std_wave: np.ndarray,
    std_bandpass: np.ndarray,
    obs_wave: np.ndarray,
    obs_count: np.ndarray,
    obs_err: np.ndarray,
    obs_valid: np.ndarray,
):
    """Flux-conserving pixel-overlap integration over standard bandpasses."""
    edges = _compute_bin_edges(obs_wave)
    obs_lo = edges[:-1]
    obs_hi = edges[1:]
    dw_obs = float(np.median(np.diff(obs_wave))) if obs_wave.size > 1 else 1.0
    out_c = np.full(std_wave.size, np.nan, dtype=float)
    out_e = np.full(std_wave.size, np.nan, dtype=float)
    has_err = obs_err is not None and obs_err.size == obs_wave.size

    for i, (wc, bp) in enumerate(zip(std_wave, std_bandpass)):
        half = 0.5 * max(float(bp), 1.5 * dw_obs)
        lo = wc - half
        hi = wc + half
        width = hi - lo
        if width <= 0.0:
            continue
        if min(hi, edges[-1]) - max(lo, edges[0]) < 0.5 * width:
            continue

        j0 = max(0, int(np.searchsorted(obs_hi, lo, side="right")) - 1)
        j1 = min(
            obs_wave.size, int(np.searchsorted(obs_lo, hi, side="left")) + 1
        )
        ov = np.maximum(
            0.0, np.minimum(obs_hi[j0:j1], hi) - np.maximum(obs_lo[j0:j1], lo)
        )
        sel = (ov > 0.0) & obs_valid[j0:j1]
        tot_ov = float(np.sum(ov[sel]))
        if tot_ov < 0.7 * width:
            all_cov = float(np.sum(ov[ov > 0.0]))
            if not (tot_ov >= 0.49 * width and tot_ov >= 0.99 * all_cov):
                continue

        w_ov = ov[sel]
        out_c[i] = float(np.sum(w_ov * obs_count[j0:j1][sel])) / tot_ov
        if has_err:
            e_sel = obs_err[j0:j1][sel]
            if np.all(np.isfinite(e_sel)) and np.all(e_sel > 0.0):
                out_e[i] = float(np.sqrt(np.sum((w_ov * e_sel) ** 2))) / tot_ov
    return out_c, out_e


def _match_template_lsf(
    obs_wave: np.ndarray,
    obs_count: np.ndarray,
    obs_valid: np.ndarray,
    std_wave: np.ndarray,
    std_flux: np.ndarray,
):
    """Match a higher-resolution standard template LSF to the observation.

    Finds the Gaussian broadening sigma (in Angstrom) that minimizes robust
    second-difference roughness of log10(F_conv / C_obs) across stellar
    features, then resamples the broadened template onto ``obs_wave``.
    """
    f0 = spectres(obs_wave, std_wave, std_flux, verbose=False)
    if obs_wave.size < 40 or int(np.sum(obs_valid)) < 30:
        return f0, 0.0

    pad = 150.0
    sel_t = (std_wave >= obs_wave[0] - pad) & (std_wave <= obs_wave[-1] + pad)
    if int(np.sum(sel_t)) < 20:
        return f0, 0.0

    sw = std_wave[sel_t]
    sf = std_flux[sel_t]
    dw_obs = float(np.median(np.diff(obs_wave)))
    dw_std = float(np.median(np.diff(sw)))
    if dw_obs <= 0.0 or dw_std <= 0.0:
        return f0, 0.0

    dw_target = min(1.0 if dw_obs > 2.0 else 0.5, 0.25 * dw_obs)
    dw_fine = min(max(dw_std, dw_target), 0.5 * dw_obs)
    n_fine = min(12001, max(100, int(np.ceil((sw[-1] - sw[0]) / dw_fine)) + 1))
    wf = np.linspace(sw[0], sw[-1], n_fine)
    dw_fine = float(wf[1] - wf[0])
    if dw_std < 0.7 * dw_fine:
        ff = spectres(wf, sw, sf, verbose=False)
        bad_ff = ~np.isfinite(ff)
        if np.any(bad_ff):
            ff[bad_ff] = np.interp(wf[bad_ff], sw, sf)
    else:
        ff = np.interp(wf, sw, sf)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_f0 = np.log10(f0)
        log_c = np.log10(obs_count)
    good = obs_valid & np.isfinite(log_c) & np.isfinite(log_f0)
    n_good = int(np.sum(good))
    if n_good < 30:
        return f0, 0.0

    win_feat = min(
        max(7, int(round(150.0 / dw_obs)) | 1), max(7, (n_good // 3) | 1)
    )
    lf_good = log_f0[good]
    lf_med = median_filter(lf_good, size=win_feat)
    feat_amp = float(np.percentile(np.abs(lf_good - lf_med), 98))
    if feat_amp < 0.01:
        return f0, 0.0

    d2_f0 = np.abs(
        np.diff(lf_good, n=2, prepend=lf_good[0], append=lf_good[-1])
    )
    d2_thresh = float(np.percentile(d2_f0, 85))
    feat_mask_good = (np.abs(lf_good - lf_med) > 0.015) | (
        d2_f0 > max(d2_thresh, 0.002)
    )
    if int(np.sum(feat_mask_good)) < 8:
        feat_mask_good = np.ones(n_good, dtype=bool)
    step = max(1, int(round(12.0 / dw_obs)))

    def _eval_sigma(sigma_a: float) -> float:
        if sigma_a <= 0.05:
            fc = ff
        else:
            fc = gaussian_filter1d(ff, sigma_a / dw_fine, mode="nearest")
        f_res = spectres(obs_wave, wf, fc, verbose=False)
        ok = good & np.isfinite(f_res) & (f_res > 0.0)
        n_ok = int(np.sum(ok))
        if n_ok < 20 or n_ok <= 2 * step + 2:
            return 1e9
        r_ok = np.log10(f_res[ok]) - log_c[ok]
        d2 = np.abs(
            r_ok[: -2 * step] - 2.0 * r_ok[step:-step] + r_ok[2 * step :]
        )
        if n_ok == n_good:
            fm = feat_mask_good[step:-step]
        else:
            fm = np.ones(d2.size, dtype=bool)
        vals = d2[fm] if int(np.sum(fm)) >= 5 else d2
        cap = float(np.percentile(vals, 90)) + 1e-6
        return float(np.mean(np.minimum(vals, cap)))

    grid = [0.0, 1.0, 2.0, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0]
    vals = [_eval_sigma(s) for s in grid]
    best_i = int(np.argmin(vals))
    lo_s = grid[max(0, best_i - 1)]
    hi_s = grid[min(len(grid) - 1, best_i + 1)]
    res = minimize_scalar(
        _eval_sigma,
        bounds=(lo_s, hi_s),
        method="bounded",
        options={"xatol": 0.15},
    )
    best_sigma = float(res.x) if res.fun < vals[0] * 0.95 else 0.0
    if best_sigma > 0.05:
        fc = gaussian_filter1d(ff, best_sigma / dw_fine, mode="nearest")
        f_matched = spectres(obs_wave, wf, fc, verbose=False)
        return f_matched, best_sigma
    return f0, 0.0


def _odd_extrap_median_filter(
    x: np.ndarray, y: np.ndarray, win_pts: int
) -> np.ndarray:
    """1-D median filter with robust linear boundary extrapolation."""
    n = y.size
    if win_pts < 3 or n < 5:
        return y.copy()
    win_pts = int(win_pts) | 1
    half = win_pts // 2
    if half >= n:
        half = max(1, (n - 1) // 2)
        win_pts = 2 * half + 1

    k_edge = min(max(3, half // 2), n - 1)
    dx_lo = x[1 : k_edge + 1] - x[0]
    slope_lo = float(
        np.median((y[1 : k_edge + 1] - y[0]) / np.maximum(dx_lo, 1e-12))
    )
    dx_hi = x[-1] - x[-k_edge - 1 : -1]
    slope_hi = float(
        np.median((y[-1] - y[-k_edge - 1 : -1]) / np.maximum(dx_hi, 1e-12))
    )

    dx_left = x[half:0:-1] - x[0]
    y_left = y[0] - slope_lo * dx_left
    dx_right = x[-1] - x[-2 : -half - 2 : -1]
    y_right = y[-1] + slope_hi * dx_right
    y_pad = np.concatenate((y_left, y, y_right))
    return median_filter(y_pad, size=win_pts, mode="nearest")[half : half + n]


def _compute_hampel_weights(
    x: np.ndarray, y: np.ndarray, sigma_est: float
) -> np.ndarray:
    """Multi-scale edge-preserving Hampel outlier weights in log10(S) space."""
    n = y.size
    dw_med = float(np.median(np.diff(x))) if n > 1 else 1.0
    hw = np.ones(n, dtype=float)

    # Scale 1: narrow spikes (~40 A)
    if n >= 12 and dw_med <= 60.0:
        w1 = min(
            max(5, int(round(40.0 / max(dw_med, 1e-6))) | 1),
            max(5, (n // 6) | 1),
        )
        y_med1 = _odd_extrap_median_filter(x, y, w1)
        r1 = np.abs(y - y_med1)
        s1 = max(1.4826 * float(np.median(r1)), 1.5 * sigma_est, 0.003)
        thresh1 = max(3.5 * s1, 0.015 if dw_med > 25.0 else 0.0)
        hw1 = np.where(
            r1 <= thresh1, 1.0, (thresh1 / np.maximum(r1, 1e-12)) ** 4
        )
        hw1 = np.where(r1 > 1.8 * thresh1, 0.0, hw1)
        hw *= hw1

    # Scale 2: medium non-monotonic bumps (~220 A, dense grids only)
    if n >= 40 and dw_med <= 25.0:
        w2 = min(
            max(9, int(round(220.0 / max(dw_med, 1e-6))) | 1),
            max(9, (n // 4) | 1),
        )
        y_med2 = _odd_extrap_median_filter(x, y, w2)
        r2 = np.abs(y - y_med2)
        s2 = max(1.4826 * float(np.median(r2)), 1.5 * sigma_est, 0.004)
        thresh2 = max(4.0 * s2, 0.020)
        hw2 = np.where(
            r2 <= thresh2, 1.0, (thresh2 / np.maximum(r2, 1e-12)) ** 4
        )
        hw2 = np.where(r2 > 1.5 * thresh2, 0.0, hw2)
        hw *= hw2

    return hw


def _build_greville_diff_matrices(knots: np.ndarray, k: int):
    """Exact 1st, 2nd, and 3rd divided-difference matrices on Greville nodes."""
    m = knots.size - k - 1
    grev = np.array(
        [np.mean(knots[j + 1 : j + k + 1]) for j in range(m)], dtype=float
    )
    d1 = np.zeros((max(0, m - 1), m), dtype=float)
    for j in range(m - 1):
        h = max(grev[j + 1] - grev[j], 1e-12)
        w = np.sqrt(h)
        d1[j, j] = -w / h
        d1[j, j + 1] = w / h

    d2 = np.zeros((max(0, m - 2), m), dtype=float)
    for j in range(m - 2):
        h0 = max(grev[j + 1] - grev[j], 1e-12)
        h1 = max(grev[j + 2] - grev[j + 1], 1e-12)
        hm = 0.5 * (h0 + h1)
        w = np.sqrt(hm)
        d2[j, j] = w * (2.0 / (h0 * (h0 + h1)))
        d2[j, j + 1] = w * (-2.0 / (h0 * h1))
        d2[j, j + 2] = w * (2.0 / (h1 * (h0 + h1)))

    d3 = np.zeros((max(0, m - 3), m), dtype=float)
    for j in range(m - 3):
        g0, g1, g2, g3 = grev[j], grev[j + 1], grev[j + 2], grev[j + 3]
        hm = max((g3 - g0) / 3.0, 1e-12)
        w = np.sqrt(hm)
        h01 = max(g1 - g0, 1e-12)
        h02 = max(g2 - g0, 1e-12)
        h03 = max(g3 - g0, 1e-12)
        h12 = max(g2 - g1, 1e-12)
        h13 = max(g3 - g1, 1e-12)
        h23 = max(g3 - g2, 1e-12)
        d3[j, j] = -w * 6.0 / (h01 * h02 * h03)
        d3[j, j + 1] = w * 6.0 / (h01 * h12 * h13)
        d3[j, j + 2] = -w * 6.0 / (h02 * h12 * h23)
        d3[j, j + 3] = w * 6.0 / (h03 * h13 * h23)
    return d1, d2, d3


def _make_linear_extrap_evaluator(
    core_fn: Callable,
    x_min: float,
    x_max: float,
    y_lo: float,
    y_hi: float,
    slope_lo: float,
    slope_hi: float,
) -> Callable:
    """Wrap an interior interpolator with smooth C^1 linear extrapolation."""

    def _eval(xq):
        arr = np.asarray(xq, dtype=float)
        orig_shape = arr.shape
        arr1 = arr.ravel()
        out = np.empty(arr1.size, dtype=float)
        in_lo = arr1 < x_min
        in_hi = arr1 > x_max
        in_mid = ~(in_lo | in_hi)
        if np.any(in_mid):
            out[in_mid] = core_fn(arr1[in_mid])
        if np.any(in_lo):
            out[in_lo] = y_lo + slope_lo * (arr1[in_lo] - x_min)
        if np.any(in_hi):
            out[in_hi] = y_hi + slope_hi * (arr1[in_hi] - x_max)
        if orig_shape == ():
            return float(out[0])
        return out.reshape(orig_shape)

    return _eval


def _fit_adaptive_pspline(
    x: np.ndarray,
    y: np.ndarray,
    w_base: np.ndarray,
    k: int = 3,
    smoothing: float = None,
) -> Callable:
    """Fit an edge-preserving adaptive penalized B-spline in log10(S) space."""
    n = x.size
    x_min = float(x[0])
    x_max = float(x[-1])
    span = x_max - x_min
    u = (x - x_min) / span

    if n >= 5:
        d2_y = np.diff(y, n=2)
        sigma_est = max(
            1.4826 * float(np.median(np.abs(d2_y))) / np.sqrt(6.0), 1e-4
        )
    else:
        sigma_est = 0.005

    w0 = w_base * _compute_hampel_weights(x, y, sigma_est)
    if int(np.sum(w0 > 0.0)) < 6:
        w0 = w_base.copy()

    k_eff = min(max(int(k), 1), min(5, n - 1))
    u_act = u[w0 > 0.0]
    n_act = u_act.size
    n_int = min(max(12, int(span / 35.0)), max(6, n_act // 4), 140)
    t_int = np.unique(
        np.quantile(u_act, np.linspace(0.0, 1.0, n_int + 2)[1:-1])
    )
    t_int = t_int[(t_int > 1e-6) & (t_int < 1.0 - 1e-6)]
    knots = np.concatenate(([0.0] * (k_eff + 1), t_int, [1.0] * (k_eff + 1)))
    m = knots.size - k_eff - 1

    basis = itp.BSpline.design_matrix(u, knots, k_eff)
    d1, d2, d3 = _build_greville_diff_matrices(knots, k_eff)
    d_pen = d3 if (k_eff >= 2 and m >= 4) else d2
    p_base = d_pen.T @ d_pen
    p1_base = d1.T @ d1

    btw0 = basis.T.multiply(w0)
    btwb = (btw0 @ basis).toarray()
    btwy = np.asarray(btw0 @ y).ravel()
    n_eff = float(n_act)
    scale_ratio = float(np.trace(btwb)) / max(float(np.trace(p_base)), 1e-12)
    scale_p1 = float(np.trace(btwb)) / max(float(np.trace(p1_base)), 1e-12)

    def _gcv_score(log10_alpha: float) -> float:
        lam = (10.0**log10_alpha) * scale_ratio
        mat = btwb + lam * p_base + (1e-8 * scale_p1) * p1_base
        try:
            chol = np.linalg.cholesky(mat)
        except np.linalg.LinAlgError:
            return 1e30
        c_try = np.linalg.solve(chol.T, np.linalg.solve(chol, btwy))
        resid = y - basis @ c_try
        rss = float(np.sum(w0 * resid * resid))
        inv_btwb = np.linalg.solve(chol.T, np.linalg.solve(chol, btwb))
        edf = float(np.trace(inv_btwb))
        denom_g = max(1.0 - 1.4 * edf / max(n_eff, 1.0), 1e-4)
        return rss / (denom_g * denom_g)

    alphas = np.linspace(-6.0, 3.0, 19)
    gcv_vals = [_gcv_score(float(a)) for a in alphas]
    best_idx = int(np.argmin(gcv_vals))
    lo_a = float(alphas[max(0, best_idx - 1)])
    hi_a = float(alphas[min(len(alphas) - 1, best_idx + 1)])
    res_gcv = minimize_scalar(
        _gcv_score,
        bounds=(lo_a, hi_a),
        method="bounded",
        options={"xatol": 0.1},
    )
    lam_opt = (10.0 ** float(res_gcv.x)) * scale_ratio
    if smoothing is not None and smoothing > 0.0:
        lam_opt *= float(smoothing)

    w_data = w0.copy()
    w_pen = np.ones(d_pen.shape[0], dtype=float)
    coef = np.zeros(m, dtype=float)
    pos = w0 > 0.0

    for _ in range(6):
        btw = basis.T.multiply(w_data)
        mat = (
            (btw @ basis).toarray()
            + lam_opt * (d_pen.T * w_pen) @ d_pen
            + (1e-8 * scale_p1) * p1_base
        )
        rhs = np.asarray(btw @ y).ravel()
        try:
            coef = np.linalg.solve(mat, rhs)
        except np.linalg.LinAlgError:
            coef, _, _, _ = np.linalg.lstsq(mat, rhs, rcond=None)

        resid = y - basis @ coef
        mad = 1.4826 * float(
            np.median(np.abs(resid[pos] - np.median(resid[pos])))
        )
        r_scale = max(mad, sigma_est, 0.002)
        w_rob = 1.0 / (1.0 + (resid / (3.0 * r_scale)) ** 2) ** 2
        w_data = w0 * w_rob

        if d_pen.shape[0] > 0:
            dc = np.abs(d_pen @ coef)
            if dc.size >= 3:
                dc_sm = np.convolve(
                    np.pad(dc, 1, mode="edge"),
                    [0.25, 0.5, 0.25],
                    mode="valid",
                )
            else:
                dc_sm = dc
            d_med = max(1.4826 * float(np.median(dc_sm)), 1e-4)
            w_pen = 0.03 + (1.0 - 0.03) / (1.0 + (dc_sm / (2.5 * d_med)) ** 2)

    bspl = itp.BSpline(knots, coef, k_eff, extrapolate=False)
    y_lo = float(bspl(0.0))
    y_hi = float(bspl(1.0))
    du = min(0.02, max(0.005, 1.0 / max(m, 4)))
    slope_lo = (float(bspl(du)) - y_lo) / (du * span)
    slope_hi = (y_hi - float(bspl(1.0 - du))) / (du * span)

    return _make_linear_extrap_evaluator(
        lambda x_in: bspl((x_in - x_min) / span),
        x_min,
        x_max,
        y_lo,
        y_hi,
        slope_lo,
        slope_hi,
    )


def _fit_pchip_sensitivity(
    x: np.ndarray,
    y: np.ndarray,
    k: int = 3,
    robust: bool = True,
) -> Callable:
    """Shape-preserving PCHIP (or linear if k==1) with linear extrapolation."""
    xk = x.copy()
    yk = y.copy()

    if int(k) <= 1 or xk.size == 2:
        slope_lo = float((yk[1] - yk[0]) / (xk[1] - xk[0]))
        slope_hi = float((yk[-1] - yk[-2]) / (xk[-1] - xk[-2]))
        return _make_linear_extrap_evaluator(
            lambda x_in: np.interp(x_in, xk, yk),
            float(xk[0]),
            float(xk[-1]),
            float(yk[0]),
            float(yk[-1]),
            slope_lo,
            slope_hi,
        )

    if robust:
        if xk.size > 35:
            d2_y = np.diff(yk, n=2)
            sigma_est = max(
                1.4826 * float(np.median(np.abs(d2_y))) / np.sqrt(6.0), 1e-4
            )
            hw = _compute_hampel_weights(xk, yk, sigma_est)
            if int(np.sum(hw > 0.0)) >= 3:
                xk = xk[hw > 0.0]
                yk = yk[hw > 0.0]
        elif xk.size >= 6:
            keep = np.ones(xk.size, dtype=bool)
            for _ in range(2):
                idx = np.flatnonzero(keep)
                if idx.size < 5:
                    break
                xc = xk[idx]
                yc = yk[idx]
                loo = np.zeros(idx.size, dtype=float)
                for j in range(1, idx.size - 1):
                    t = (xc[j] - xc[j - 1]) / (xc[j + 1] - xc[j - 1])
                    y_pred = yc[j - 1] + t * (yc[j + 1] - yc[j - 1])
                    loo[j] = abs(yc[j] - y_pred)
                med_loo = max(1.4826 * float(np.median(loo[1:-1])), 0.015)
                bad_inner = np.flatnonzero(loo > max(5.0 * med_loo, 0.08))
                if bad_inner.size == 0:
                    break
                worst = bad_inner[int(np.argmax(loo[bad_inner]))]
                keep[idx[worst]] = False
            xk = xk[keep]
            yk = yk[keep]

    pchip = itp.PchipInterpolator(xk, yk, extrapolate=False)
    slope_lo = float((yk[1] - yk[0]) / (xk[1] - xk[0]))
    slope_hi = float((yk[-1] - yk[-2]) / (xk[-1] - xk[-2]))
    return _make_linear_extrap_evaluator(
        pchip,
        float(xk[0]),
        float(xk[-1]),
        float(yk[0]),
        float(yk[-1]),
        slope_lo,
        slope_hi,
    )


def _fit_chebyshev_sensitivity(
    x: np.ndarray,
    y: np.ndarray,
    w_base: np.ndarray,
    deg: int = 7,
    robust: bool = True,
) -> Callable:
    """Well-conditioned Chebyshev polynomial fit with linear extrapolation."""
    n = x.size
    x_min = float(x[0])
    x_max = float(x[-1])
    span = x_max - x_min
    deg_eff = min(max(int(deg), 0), n - 1)

    if robust:
        if n >= 5:
            d2_y = np.diff(y, n=2)
            sigma_est = max(
                1.4826 * float(np.median(np.abs(d2_y))) / np.sqrt(6.0), 1e-4
            )
        else:
            sigma_est = 0.005
        w0 = w_base * _compute_hampel_weights(x, y, sigma_est)
        if int(np.sum(w0 > 0.0)) < deg_eff + 1:
            w0 = w_base.copy()
        w_cur = w0.copy()
        poly = chebyshev.Chebyshev.fit(
            x,
            y,
            deg=deg_eff,
            domain=[x_min, x_max],
            w=np.sqrt(np.maximum(w_cur, 0.0)),
        )
        pos = w0 > 0.0
        for _ in range(5):
            resid = y - poly(x)
            mad = 1.4826 * float(
                np.median(np.abs(resid[pos] - np.median(resid[pos])))
            )
            r_scale = max(mad, sigma_est, 0.002)
            w_rob = 1.0 / (1.0 + (resid / (2.5 * r_scale)) ** 2) ** 2
            w_cur = w0 * w_rob
            if int(np.sum(w_cur > 0.0)) < deg_eff + 1:
                break
            poly = chebyshev.Chebyshev.fit(
                x,
                y,
                deg=deg_eff,
                domain=[x_min, x_max],
                w=np.sqrt(np.maximum(w_cur, 0.0)),
            )
    else:
        poly = chebyshev.Chebyshev.fit(
            x,
            y,
            deg=deg_eff,
            domain=[x_min, x_max],
            w=np.sqrt(np.maximum(w_base, 0.0)),
        )

    y_lo = float(poly(x_min))
    y_hi = float(poly(x_max))
    dx = min(0.02 * span, max(1.0, 0.005 * span))
    slope_lo = (float(poly(x_min + dx)) - y_lo) / dx
    slope_hi = (y_hi - float(poly(x_max - dx))) / dx
    return _make_linear_extrap_evaluator(
        poly, x_min, x_max, y_lo, y_hi, slope_lo, slope_hi
    )


class StandardLibrary:
    """
    This class handles flux calibration by comparing the extracted and
    wavelength-calibrated standard observation to the "ground truth"
    from

    https://github.com/iraf-community/iraf/tree/master/noao/lib/onedstandards
    https://www.eso.org/sci/observing/tools/standards/spectra.html

    See explanation notes at those links for details.

    Parameters
    ----------
    verbose: bool (Default: True)
        Set to False to suppress all verbose warnings, except for
        critical failure.
    logger_name: str (Default: StandardLibrary)
        This will set the name of the logger, if the name is used already,
        it will reference to the existing logger. This will be the
        first part of the default log file name unless log_file_name is
        provided.
    log_level: str (Default: 'INFO')
        Four levels of logging are available, in decreasing order of
        information and increasing order of severity: (1) DEBUG, (2) INFO,
        (3) WARNING, (4) ERROR and (5) CRITICAL. WARNING means that
        there is suboptimal operations in some parts of that step. ERROR
        means that the requested operation cannot be performed, but the
        software can handle it by either using the default setting or
        skipping the operation. CRITICAL means that the requested
        operation cannot be resolved without human interaction, this is
        most usually coming from missing data.
    log_file_folder: None or str (Default: "default")
        Folder in which the file is save, set to default to save to the
        current path.
    log_file_name: None or str (Default: None)
        File name of the log, set to None to logging.warning to screen
        only.

    """

    def __init__(
        self,
        verbose: bool = True,
        logger_name: str = "StandardLibrary",
        log_level: str = "INFO",
        log_file_folder: str = "default",
        log_file_name: str = None,
    ):
        # Set-up logger
        self.logger = logging.getLogger(logger_name)
        if (log_level == "CRITICAL") or (not verbose):
            self.logger.setLevel(logging.CRITICAL)
        elif log_level == "ERROR":
            self.logger.setLevel(logging.ERROR)
        elif log_level == "WARNING":
            self.logger.setLevel(logging.WARNING)
        elif log_level == "INFO":
            self.logger.setLevel(logging.INFO)
        elif log_level == "DEBUG":
            self.logger.setLevel(logging.DEBUG)
        else:
            raise ValueError("Unknonw logging level.")

        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
            datefmt="%a, %d %b %Y %H:%M:%S",
        )

        if log_file_name is None:
            # Only print log to screen
            self.handler = logging.StreamHandler()
        else:
            if log_file_name == "default":
                d_str = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
                log_file_name = f"{logger_name}_{d_str}.log"
            # Save log to file
            if log_file_folder == "default":
                log_file_folder = ""

            self.handler = logging.FileHandler(
                os.path.join(log_file_folder, log_file_name), "a+"
            )

        self.handler.setFormatter(formatter)
        for old_handler in self.logger.handlers[:]:
            self.logger.removeHandler(old_handler)
            old_handler.close()
        self.logger.addHandler(self.handler)

        self.verbose = verbose

        self.standard_fluxmag_true = False
        self.standard_wave_true = False
        self.standard_bandpass = None

        self.library = None
        self.target = None
        self.designation = None
        self.ftype = "flux"
        self.cutoff = 0.4

        self.designation_to_lib_filename = None
        self.lib_to_filename = None
        self.lib_to_designation = None
        self.filename_to_lib = None

        self.spectrum_oned_imported = False

        self._load_standard_dictionary()

    def _load_standard_dictionary(self):
        """
        Load the dictionaries containing the names of all the standard stars.

        """

        standards = files("aspired").joinpath("standards")
        with standards.joinpath("designation_to_lib_filename.json").open(
            encoding="ascii"
        ) as handle:
            self.designation_to_lib_filename = json.load(handle)
        with standards.joinpath("lib_to_filename.json").open(
            encoding="ascii"
        ) as handle:
            self.lib_to_filename = json.load(handle)
        with standards.joinpath("lib_to_designation.json").open(
            encoding="ascii"
        ) as handle:
            self.lib_to_designation = json.load(handle)
        with standards.joinpath("filename_to_lib.json").open(
            encoding="ascii"
        ) as handle:
            self.filename_to_lib = json.load(handle)

        self.designation_list = self.designation_to_lib_filename.keys()
        self.lib_list = self.lib_to_filename.keys()
        self.filename_list = self.filename_to_lib.keys()

    def _get_eso_standard(self):
        """
        Formatter for reading the ESO standards.

        """

        folder = self.library

        # first letter of the file name
        if self.ftype == "flux":
            filename = "f"

        else:
            filename = "m"

        # match the target designation to the file name
        filename += self.designation_to_lib_filename[self.designation][
            self.library
        ]

        # the extension
        filename += ".dat"

        filepath = os.path.join(base_dir, "standards", folder, filename)

        flux_table_for_magnitude = False
        if self.ftype == "mag" and not os.path.isfile(filepath):
            flux_path = os.path.join(
                base_dir, "standards", folder, "f" + filename[1:]
            )
            if os.path.isfile(flux_path):
                filepath = flux_path
                flux_table_for_magnitude = True

        _f = np.loadtxt(filepath)

        self.standard_wave_true = _f[:, 0]
        self.standard_fluxmag_true = _f[:, 1]
        self.standard_bandpass = None

        if self.library != "esoxshooter" and _f.ndim == 2:
            is_flux_file = os.path.basename(filepath).startswith("f")
            if is_flux_file and _f.shape[1] >= 4:
                bp = np.asarray(_f[:, 3], dtype=float)
                if np.all(np.isfinite(bp)) and np.all(bp > 0.0):
                    self.standard_bandpass = bp
            elif (not is_flux_file) and _f.shape[1] >= 3:
                bp = np.asarray(_f[:, 2], dtype=float)
                if np.all(np.isfinite(bp)) and np.all(bp > 0.0):
                    self.standard_bandpass = bp

        if self.ftype == "flux":
            if self.library != "esoxshooter":
                self.standard_fluxmag_true /= 10.0**16.0
        elif flux_table_for_magnitude:
            flux = self.standard_fluxmag_true / 10.0**16.0
            self.standard_fluxmag_true = -2.5 * np.log10(
                flux * 3.33564095e4 * self.standard_wave_true**2 / 3630.780548
            )

        (
            self.standard_wave_true,
            self.standard_fluxmag_true,
            self.standard_bandpass,
        ) = _sort_standard_arrays(
            self.standard_wave_true,
            self.standard_fluxmag_true,
            self.standard_bandpass,
        )

    def _get_ing_standard(self):
        """
        Formatter for reading the ING standards.

        """

        folder = self.library

        # the first part of the file name
        filename = self.designation_to_lib_filename[self.designation][
            self.library
        ]
        extension = self.library[3:]

        # last letter (or nothing) of the file name
        if self.ftype == "flux":
            if (filename == "g24" or filename == "g157") and (
                extension == "fg"
            ):
                filename += "a"

            if (filename == "h102") and (extension == "sto"):
                filename += "a"

        else:
            if filename.endswith(("old", "new")):
                filename = filename[:-3] + "a" + filename[-3:]
            elif not filename.endswith("a"):
                filename += "a"

        # the extension
        filename += "." + extension

        filepath = os.path.join(base_dir, "standards", folder, filename)

        wave = []
        fluxmag = []
        unit = None
        table_bw = None
        lambda_double = None
        with open(filepath, encoding="ascii") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if line[0] in ["*", "S"]:
                    if line.startswith("SET .Z.UNITS = "):
                        # remove all special characters and white spaces
                        unit = "".join(
                            e
                            for e in line.split('"')[1].lower()
                            if e.isalnum()
                        )
                    elif line.startswith("SET .TABLE.BANDWIDTH"):
                        try:
                            table_bw = float(line.split("=")[1].strip())
                        except (IndexError, ValueError):
                            table_bw = None
                    elif line.startswith("SET .TABLE.LAMBDA_DOUBLE"):
                        try:
                            lambda_double = float(line.split("=")[1].strip())
                        except (IndexError, ValueError):
                            lambda_double = None

                else:
                    values = line.strip().strip(":").split()
                    if values[1] != "-":
                        wave.append(float(values[0]))
                        fluxmag.append(float(values[1]))
        self.standard_wave_true = np.asarray(wave, dtype=float)
        self.standard_fluxmag_true = np.asarray(fluxmag, dtype=float)
        self.standard_bandpass = None
        if table_bw is not None and np.isfinite(table_bw) and table_bw > 0.0:
            bp = np.full_like(self.standard_wave_true, table_bw, dtype=float)
            if lambda_double is not None and np.isfinite(lambda_double):
                bp[self.standard_wave_true > lambda_double] = 2.0 * table_bw
            self.standard_bandpass = bp

        # See https://www.stsci.edu/~strolger/docs/UNITS.txt for the unit
        # conversion.
        if self.ftype == "flux":
            # Trap the ones without flux files
            if (
                extension == "mas"
                or filename == "g24a.fg"
                or filename == "g157a.fg"
                or filename == "h102a.sto"
            ):
                self.standard_fluxmag_true = (
                    10.0 ** (-(self.standard_fluxmag_true / 2.5))
                    * 3630.780548
                    / 3.33564095e4
                    / self.standard_wave_true**2
                )

            # convert milli-Jy into F_lambda
            if unit == "mjy":
                self.standard_fluxmag_true = (
                    self.standard_fluxmag_true
                    * 1e-3
                    * 2.99792458e-05
                    / self.standard_wave_true**2
                )

            # convert micro-Jy into F_lambda
            if unit == "microjanskys":
                self.standard_fluxmag_true = (
                    self.standard_fluxmag_true
                    * 1e-6
                    * 2.99792458e-05
                    / self.standard_wave_true**2
                )

        (
            self.standard_wave_true,
            self.standard_fluxmag_true,
            self.standard_bandpass,
        ) = _sort_standard_arrays(
            self.standard_wave_true,
            self.standard_fluxmag_true,
            self.standard_bandpass,
        )

    def _get_iraf_standard(self):
        """
        Formatter for reading the iraf standards.

        """

        folder = self.library

        # file name and extension
        filename = (
            self.designation_to_lib_filename[self.designation][
                self.library
            ].lower()
            + ".dat"
        )

        filepath = os.path.join(base_dir, "standards", folder, filename)

        _f = np.loadtxt(filepath, skiprows=1)

        self.standard_wave_true = _f[:, 0]
        self.standard_fluxmag_true = _f[:, 1]
        self.standard_bandpass = None
        if (
            self.library != "irafblackbody"
            and _f.ndim == 2
            and _f.shape[1] >= 3
        ):
            bp = np.asarray(_f[:, 2], dtype=float)
            if np.all(np.isfinite(bp)) and np.all(bp > 0.0):
                self.standard_bandpass = bp

        # iraf is always in AB magnitude
        if self.ftype == "flux":
            # Convert from AB mag to flux
            self.standard_fluxmag_true = (
                10.0 ** (-(self.standard_fluxmag_true / 2.5))
                * 3630.780548
                / 3.33564095e4
                / self.standard_wave_true**2
            )

        (
            self.standard_wave_true,
            self.standard_fluxmag_true,
            self.standard_bandpass,
        ) = _sort_standard_arrays(
            self.standard_wave_true,
            self.standard_fluxmag_true,
            self.standard_bandpass,
        )

    def lookup_standard_libraries(self, target: str, cutoff: float = 0.4):
        """
        Check if the requested standard and library exist. Return the three
        most similar words if the requested one does not exist. See

            https://docs.python.org/3.7/library/difflib.html

        This method tries to match the designation of the standard star
        that is available on SIMBAD or as named by the Isaac Newton Group of
        Telescopes. All comparisons are performed in lower case, all space
        and special symbols (expect ".", "+", "-", "_") are stripped.

        Parameters
        ----------
        target: str
            Name/designation of the standard star
        cutoff: float (Default: 0.4)
            The similarity toleranceold
            [0 (completely different) - 1 (identical)]

        """

        if not isinstance(target, str):
            raise TypeError(f"Target name must be str, got {type(target)}.")

        # If the provided designation exists
        if target.lower() in self.designation_list:
            designation_list = [target.lower()]
            exact_match = True

        else:
            # If the requested target is not in any library, suggest the
            # closest match, Top 5 are returned.
            # difflib uses Gestalt pattern matching.
            designation_list = difflib.get_close_matches(
                target.lower(),
                list(self.designation_to_lib_filename.keys()),
                n=5,
                cutoff=cutoff,
            )

            exact_match = False

        if not designation_list:
            error_msg = (
                "Please check the name of your standard star; nothing "
                f"shares a similarity above {cutoff}."
            )
            self.logger.critical(error_msg)
            raise ValueError(error_msg)

        matches = []
        for designation in designation_list:
            for library, filename in self.designation_to_lib_filename[
                designation
            ].items():
                pair = (filename, library)
                if pair not in matches:
                    matches.append(pair)

        if not exact_match:
            self.logger.warning(
                "Requested standard star cannot be found, a list of"
                " the closest matching names are returned:"
                f" {designation_list}."
            )

        return matches, exact_match

    def lookup_closet_match_in_library(
        self, target: str, library: str, cutoff: float = 0.4
    ):
        """
        Check if the requested standard and library exist. Only if the
        similarity is better than (by default) 0.2 a target name will be returned. See

            https://docs.python.org/3.11/library/difflib.html

        Parameters
        ----------
        target: str
            Desination of the standard star
        library: str
            Name of the library
        cutoff: float (Default: 0.4)
            The toleranceold for the word similarity in the range of [0, 1].

        Return:
        -------
        The closest designation to the target in that (closet) library.

        """

        # Load the list of libraries
        if not isinstance(target, str) or not isinstance(library, str):
            raise TypeError("target and library must be strings.")
        library_name = library.replace("_", "").lower()
        if library_name not in self.lib_to_designation:
            matches = difflib.get_close_matches(
                library_name,
                list(self.lib_to_designation),
                n=1,
                cutoff=cutoff,
            )
            if not matches:
                return None, None
            library_name = matches[0]

        if (
            target.lower() in self.designation_to_lib_filename
            and library_name
            not in self.designation_to_lib_filename[target.lower()]
        ):
            return None, library_name

        # difflib uses Gestalt pattern matching.
        designations = self.lib_to_designation[library_name]
        if target.lower() in designations:
            target_designation = target.lower()
        else:
            matches = difflib.get_close_matches(
                target.lower(), designations, n=1, cutoff=cutoff
            )
            target_designation = matches[0] if matches else None

        return target_designation, library_name

    def load_standard(
        self,
        target: str,
        library: str = None,
        ftype: str = "flux",
        cutoff: float = 0.4,
    ):
        """
        Read the standard flux/magnitude file. And return the wavelength and
        flux/mag. The units of the data are always in

        | wavelength: A
        | flux:       ergs / cm / cm / s / A
        | mag:        mag (AB)

        Parameters
        ----------
        target: string
            Name of the standard star
        library: string (Default: None)
            Name of the library of standard star
        ftype: string (Default: 'flux')
            'flux' or 'mag'
        cutoff: float (Default: 0.4)
            The toleranceold for the word similarity in the range of [0, 1].

        """

        if not isinstance(target, str):
            raise TypeError("target must be a string.")
        if not isinstance(ftype, str) or ftype.lower() not in ("flux", "mag"):
            raise ValueError("ftype must be 'flux' or 'mag'.")
        if library is not None and not isinstance(library, str):
            raise TypeError("library must be a string or None.")

        self.target = target.lower()
        self.ftype = ftype.lower()
        self.cutoff = cutoff

        # If there is a close match from the user-provided library, use
        # that first, it will only accept the library and target if the
        # cutoff is above 0.4
        self.library = library.replace("_", "").lower() if library else None
        if self.library is not None:
            (
                _designation,
                _library,
            ) = self.lookup_closet_match_in_library(
                self.target, self.library, cutoff=cutoff
            )

            if _designation is None or _library is None:
                raise ValueError(
                    f"Standard {target!r} is unavailable in library "
                    f"{library!r}."
                )
            self.designation = _designation
            self.library = _library
            self.logger.info(
                f"The requested standard star {self.target} is found in the"
                f" given library {self.library}."
            )

        # If not, search again with the first one returned from lookup.
        else:
            libraries, success = self.lookup_standard_libraries(
                self.target, cutoff=cutoff
            )
            if success:
                self.designation = self.target
            else:
                self.designation = difflib.get_close_matches(
                    self.target,
                    self.designation_to_lib_filename,
                    n=1,
                    cutoff=cutoff,
                )[0]

            if success:
                self.target, self.library = libraries[0]

            else:
                # When success is Flase, the libraries is a list of standards
                self.target, self.library = libraries[0]

                self.logger.warning(
                    f"The requested library does not exist, {self.library} "
                    "is used because it has the closest matching name."
                )

        if self.library.startswith("iraf"):
            self._get_iraf_standard()

        if self.library.startswith("ing"):
            self._get_ing_standard()

        if self.library.startswith("eso"):
            self._get_eso_standard()

    def inspect_standard(
        self,
        display: bool = True,
        renderer: str = "default",
        width: int = 1280,
        height: int = 720,
        return_jsonstring: bool = False,
        save_fig: bool = False,
        fig_type: str = "iframe+png",
        filename: str = None,
        open_iframe: bool = False,
        plot_library: str = None,
        return_figure: bool = False,
    ):
        """
        Display the standard star plot.

        Parameters
        ----------
        display: bool (Default: True)
            Set to True to display disgnostic plot.
        renderer: string (Default: default)
            plotly renderer options.
        width: int/float (Default: 1280)
            Number of pixels in the horizontal direction of the outputs
        height: int/float (Default: 720)
            Number of pixels in the vertical direction of the outputs
        return_jsonstring: bool (Default: False)
            set to True to return json string that can be rendered by Plotly
            in any support language.
        save_fig: bool (default: False)
            Save an image if set to True. Plotly uses the pio.write_html()
            or pio.write_image(). The support format types should be provided
            in fig_type.
        fig_type: string (default: 'iframe+png')
            Image type to be saved, choose from:
            jpg, png, svg, pdf and iframe. Delimiter is '+'.
        filename: str (Default: None)
            Filename for the output, all of them will share the same name but
            will have different extension.
        open_iframe: bool (Default: False)
            Open the iframe in the default browser if set to True.
        plot_library: str (Default: None)
            Choose between 'matplotlib' and 'plotly'. None uses the global
            setting, see plotting.set_plot_library(). The renderer,
            return_jsonstring, open_iframe and the 'iframe' fig_type are
            plotly-only.
        return_figure: bool (Default: False)
            Set to True to return the matplotlib or plotly figure object.

        Returns
        -------
        JSON strings if return_jsonstring is set to True (plotly only), the
        figure object if return_figure is set to True.

        """

        spec = FigureSpec(
            panels=[
                Panel(
                    traces=[
                        Trace(
                            kind="line",
                            x=self.standard_wave_true,
                            y=self.standard_fluxmag_true,
                            color="royalblue",
                            width=4,
                        )
                    ],
                    xlabel="Wavelength / A",
                    ylabel="Flux / ergs cm-2 s-1 A-1",
                )
            ],
            title=self.library + ": " + self.target + " " + self.ftype,
            width=width,
            height=height,
            show_legend=False,
            scale_toggle=True,
        )
        fig = build_figure(spec, plot_library)

        return finalise_figure(
            fig,
            display=display,
            renderer=renderer,
            save_fig=save_fig,
            fig_type=fig_type,
            filename=filename,
            default_filename="standard",
            open_iframe=open_iframe,
            return_jsonstring=return_jsonstring,
            return_figure=return_figure,
        )


class FluxCalibration(StandardLibrary):
    """
    For flux calibration using iraf, ING and ESO standards.

    """

    def __init__(
        self,
        verbose: bool = True,
        logger_name: str = "FluxCalibration",
        log_level: str = "INFO",
        log_file_folder: str = "default",
        log_file_name: str = None,
    ):
        """
        Initialise a FluxCalibration object.

        Parameters
        ----------
        verbose: bool (Default: True)
            Set to False to suppress all verbose warnings, except for
            critical failure.
        logger_name: str (Default: FluxCalibration)
            This will set the name of the logger, if the name is used already,
            it will reference to the existing logger. This will be the
            first part of the default log file name unless log_file_name is
            provided.
        log_level: str (Default: 'INFO')
            Four levels of logging are available, in decreasing order of
            information and increasing order of severity:
            CRITICAL, DEBUG, INFO, WARNING, ERROR
        log_file_folder: None or str (Default: "default")
            Folder in which the file is save, set to default to save to the
            current path.
        log_file_name: None or str (Default: None)
            File name of the log, set to None to logging.warning to screen
            only.

        """

        # Set-up logger
        self.logger = logging.getLogger(logger_name)
        if (log_level == "CRITICAL") or (not verbose):
            logging.basicConfig(level=logging.CRITICAL)
        if log_level == "ERROR":
            logging.basicConfig(level=logging.ERROR)
        if log_level == "WARNING":
            logging.basicConfig(level=logging.WARNING)
        if log_level == "INFO":
            logging.basicConfig(level=logging.INFO)
        if log_level == "DEBUG":
            logging.basicConfig(level=logging.DEBUG)
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
            datefmt="%a, %d %b %Y %H:%M:%S",
        )

        if log_file_name is None:
            # Only logging.warning log to screen
            handler = logging.StreamHandler()
        else:
            if log_file_name == "default":
                d_str = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
                log_file_name = f"{logger_name}_{d_str}.log"
            # Save log to file
            if log_file_folder == "default":
                log_file_folder = ""

            handler = logging.FileHandler(
                os.path.join(log_file_folder, log_file_name), "a+"
            )

        handler.setFormatter(formatter)
        self.logger.addHandler(handler)

        self.verbose = verbose
        self.logger_name = logger_name
        self.log_level = log_level
        self.log_file_folder = log_file_folder
        self.log_file_name = log_file_name

        # Load the dictionary
        super().__init__(
            verbose=self.verbose,
            logger_name=self.logger_name,
            log_level=self.log_level,
            log_file_folder=self.log_file_folder,
            log_file_name=self.log_file_name,
        )
        self.verbose = verbose
        self.spectrum_oned = SpectrumOneD(
            spec_id=0,
            verbose=self.verbose,
            logger_name=self.logger_name,
            log_level=self.log_level,
            log_file_folder=self.log_file_folder,
            log_file_name=self.log_file_name,
        )
        self.target_spec_id = None
        self.standard_wave_true = None
        self.standard_fluxmag_true = None
        self.standard_bandpass = None

        self.count_continuum = None
        self.flux_continuum = None

    def from_spectrum_oned(
        self,
        spectrum_oned: SpectrumOneD,
        merge: bool = False,
        overwrite: bool = False,
    ):
        """
        This function copies all the info from the spectrum_oned, because
        users may supply different level/combination of reduction, everything
        is copied from the spectrum_oned even though in most cases only a
        None will be passed.

        By default, this is passing object by reference by default, so it
        directly modifies the spectrum_oned supplied. By setting merger to
        True, it copies the data into the SpectrumOneD in the FluxCalibration
        object.

        Parameters
        ----------
        spectrum_oned: SpectrumOneD object
            The SpectrumOneD to be referenced or copied.
        merge: bool (Default: False)
            Set to True to copy everything over to the local SpectrumOneD,
            hence FluxCalibration will not be acting on the SpectrumOneD
            outside.

        """

        if merge:
            self.spectrum_oned.merge(spectrum_oned, overwrite=overwrite)

        else:
            self.spectrum_oned = spectrum_oned

        self.spectrum_oned_imported = True

    def remove_spectrum_oned(self):
        """
        Delete the spectrum_oned object.

        """

        self.spectrum_oned = SpectrumOneD(
            spec_id=0,
            verbose=self.verbose,
            logger_name=self.logger_name,
            log_level=self.log_level,
            log_file_folder=self.log_file_folder,
            log_file_name=self.log_file_name,
        )
        self.spectrum_oned_imported = False

    def load_standard(
        self,
        target: str,
        library: str = None,
        ftype: str = "flux",
        cutoff: float = 0.4,
    ):
        """
        Read the standard flux/magnitude file. And return the wavelength and
        flux/mag. The units of the data are always in

        | wavelength: A
        | flux:       ergs / cm / cm / s / A
        | mag:        mag (AB)


        Parameters
        ----------
        target: string
            Name of the standard star
        library: string (Default: None)
            Name of the library of standard star
        ftype: string (Default: 'flux')
            'flux' or 'mag'
        cutoff: float (Default: 0.4)
            The toleranceold for the word similarity in the range of [0, 1].

        """

        super().load_standard(
            target=target, library=library, ftype=ftype, cutoff=cutoff
        )
        # the best target and library found can be different from the input
        self.spectrum_oned.add_standard_star(
            library=self.library, target=self.target
        )

    def add_standard(
        self,
        wavelength: Union[np.ndarray, list],
        count: Union[np.ndarray, list],
        count_err: Union[np.ndarray, list] = None,
        count_sky: Union[np.ndarray, list] = None,
    ):
        """
        Add spectrum (wavelength, count, count_err & count_sky).

        Parameters
        ----------
        wavelength: 1-d array
            The wavelength at each pixel of the trace.
        count: 1-d array
            The summed count at each column about the trace.
        count_err: 1-d array (Default: None)
            the uncertainties of the count values
        count_sky: 1-d array (Default: None)
            The integrated sky values along each column, suitable for
            subtracting from the output of ap_extract

        """

        self.spectrum_oned.add_wavelength(wavelength)
        self.spectrum_oned.add_count(count, count_err, count_sky)

    def get_telluric_profile(
        self,
        wave: Union[np.ndarray, list],
        flux: Union[np.ndarray, list],
        continuum: Union[np.ndarray, list],
        mask_range: Union[np.ndarray, list] = [[6850, 6960], [7580, 7700]],
        return_function: bool = False,
    ):
        """
        Getting the Telluric absorption profile from the continuum of the
        standard star spectrum.

        Parameters
        ----------
        wave: list or 1-d array (N)
            Wavelength.
        flux: list or 1-d array (N)
            Flux.
        continuum: list or 1-d array (N)
            Continuum Flux.
        mask_range: list of list
            list of lists with 2 values indicating the range marked by each
            of the Telluric regions.
        return_function: bool (Default: False)
            Set to True to explicitly return the interpolated function of
            the Telluric profile.

        """

        telluric_profile = np.zeros_like(wave)

        # Get the continuum of the spectrum
        # This should give the POSITIVE values over the telluric region
        residual = continuum - flux

        for m_range in mask_range:
            # Get the indices for the two sides of the masking region
            # at the native pixel scale
            left_of_mask = np.where(wave <= m_range[0])[0]
            right_of_mask = np.where(wave >= m_range[1])[0]

            if (len(left_of_mask) == 0) or (len(right_of_mask) == 0):
                continue

            left_telluric_start = int(max(left_of_mask))
            right_telluric_end = int(min(right_of_mask)) + 1

            telluric_profile[left_telluric_start:right_telluric_end] = (
                residual[left_telluric_start:right_telluric_end]
            )

        # normalise the profile
        telluric_factor = np.ptp(telluric_profile)
        telluric_profile /= telluric_factor

        # If the spectrum doesn't cover any given telluric mask regions
        if np.isnan(telluric_profile).all():
            telluric_profile = np.zeros_like(telluric_profile)

        telluric_func = itp.interp1d(
            wave, telluric_profile, fill_value="extrapolate"
        )

        self.spectrum_oned.add_telluric_func(telluric_func)
        self.spectrum_oned.add_telluric_profile(telluric_profile)
        self.spectrum_oned.add_telluric_factor(telluric_factor)

        if return_function:
            return telluric_func, telluric_profile, telluric_factor

    def inspect_telluric_profile(
        self,
        display: bool = True,
        renderer: str = "default",
        width: int = 1280,
        height: int = 720,
        return_jsonstring: bool = False,
        save_fig: bool = False,
        fig_type: str = "iframe+png",
        filename: str = None,
        open_iframe: bool = False,
        plot_library: str = None,
        return_figure: bool = False,
    ):
        """
        Display the Telluric profile.

        Parameters
        ----------
        display: bool (Default: True)
            Set to True to display disgnostic plot.
        renderer: string (Default: 'default')
            plotly renderer options.
        width: int/float (Default: 1280)
            Number of pixels in the horizontal direction of the outputs
        height: int/float (Default: 720)
            Number of pixels in the vertical direction of the outputs
        return_jsonstring: bool (Default: False)
            set to True to return json string that can be rendered by Plotly
            in any support language.
        save_fig: bool (default: False)
            Save an image if set to True. Plotly uses the pio.write_html()
            or pio.write_image(). The support format types should be provided
            in fig_type.
        fig_type: string (default: 'iframe+png')
            Image type to be saved, choose from:
            jpg, png, svg, pdf and iframe. Delimiter is '+'.
        filename: str (Default: None)
            Filename for the output, all of them will share the same name but
            will have different extension.
        open_iframe: bool (Default: False)
            Open the iframe in the default browser if set to True.
        plot_library: str (Default: None)
            Choose between 'matplotlib' and 'plotly'. None uses the global
            setting, see plotting.set_plot_library(). The renderer,
            return_jsonstring, open_iframe and the 'iframe' fig_type are
            plotly-only.
        return_figure: bool (Default: False)
            Set to True to return the matplotlib or plotly figure object.

        Returns
        -------
        JSON strings if return_jsonstring is set to True (plotly only), the
        figure object if return_figure is set to True.

        """
        wave = np.asarray(self.spectrum_oned.wave)
        telluric = self.spectrum_oned.telluric_func(wave)
        self.logger.debug(wave)
        self.logger.debug(telluric)

        spec = FigureSpec(
            panels=[
                Panel(
                    traces=[
                        Trace(
                            kind="line",
                            x=wave,
                            y=telluric,
                            color="royalblue",
                            width=4,
                            name="Flux",
                        )
                    ],
                    xlabel="Wavelength / A",
                    ylabel="Flux",
                )
            ],
            title="Telluric Profile",
            width=width,
            height=height,
        )
        fig = build_figure(spec, plot_library)

        return finalise_figure(
            fig,
            display=display,
            renderer=renderer,
            save_fig=save_fig,
            fig_type=fig_type,
            filename=filename,
            default_filename="telluric_profile",
            open_iframe=open_iframe,
            return_jsonstring=return_jsonstring,
            return_figure=return_figure,
        )

    def get_sensitivity(
        self,
        k: int = 3,
        method: str = "interpolate",
        mask_range: Union[np.ndarray, list] = [
            [6850.0, 6960.0],
            [7580.0, 7700.0],
        ],
        mask_fit_order: int = 1,
        mask_fit_size: int = 3,
        smooth: bool = True,
        return_function: bool = True,
        sens_deg: int = 7,
        use_continuum: bool = False,
        airmass: float = 1.0,
        extinction_func: Callable = None,
        match_lsf: bool = True,
        smoothing: float = None,
        **kwargs: str,
    ):
        """
        Compute the instrument sensitivity curve in log10(flux / (count / s))
        space by matching the observed standard star spectrum to the
        literature template without pre-smoothing the observed counts.

        When the literature standard is coarser than the observed spectrum,
        the observed counts are integrated over the literature bandpass widths
        (falling back to local bin widths when unavailable). When the template
        is finer than the observed spectrum and ``smooth`` and ``match_lsf``
        are enabled, the template is Gaussian-broadened to match the observed
        instrumental resolution before flux-conserving resampling with
        ``spectresc.spectres()``. Telluric regions in ``mask_range`` are
        excluded from the fit rather than linearly patched.

        The sensitivity curve is fitted in ``log10(sensitivity)`` space using
        an edge-preserving adaptive penalized B-spline (with multi-scale
        Hampel spike rejection, GCV smoothing selection, and IRLS adaptive
        curvature weighting), a shape-preserving PCHIP interpolator, or a
        robust Chebyshev polynomial, all with smooth linear edge extrapolation.

        Parameters
        ----------
        k: integer [1, 2, 3, 4, 5 only]
            The order of the spline.
        method: str (Default: 'interpolate')
            Fitting method: ``'interpolate'`` (adaptive edge-preserving
            penalized B-spline on dense grids, shape-preserving PCHIP on
            sparse grids or when ``smooth=False``), ``'pchip'``
            (shape-preserving cubic Hermite interpolation), or
            ``'polynomial'`` (Chebyshev polynomial on the normalized
            wavelength domain).
        mask_range: None or list of list
            Wavelength intervals (in Angstrom) excluded when fitting the
            sensitivity curve, e.g. Telluric bands. None for no mask. List
            of lists has the pattern ``[[min_1, max_1], [min_2, max_2], ...]``.
        mask_fit_order: int (Default: 1)
            Retained for backward compatibility. Masked intervals are excluded
            directly from the sensitivity fit.
        mask_fit_size: int (Default: 3)
            Retained for backward compatibility. Masked intervals are excluded
            directly from the sensitivity fit.
        smooth: bool (Default: True)
            When True, apply resolution matching (if ``match_lsf=True``),
            multi-scale Hampel outlier rejection, and adaptive smoothing in
            ``log10(sensitivity)`` space. When False, fit directly to the
            matched unsmoothed sensitivity points.
        return_function: bool (Default: True)
            Set to True to explicitly return the callable sensitivity
            function (returning ``log10(sensitivity)``).
        sens_deg: int (Default: 7)
            The degree of the Chebyshev polynomial, only used if
            ``method='polynomial'``.
        use_continuum: bool (Default: False)
            Set to True to use ``count_continuum`` instead of ``count`` when
            computing the sensitivity function.
        airmass: float (Default: 1.0)
            Airmass of the standard observation. When ``extinction_func`` is
            supplied, the observed counts are corrected to airmass 1.0 before
            computing the sensitivity curve.
        extinction_func: callable or None (Default: None)
            Function that returns atmospheric extinction in magnitudes per
            airmass for input wavelengths in Angstrom.
        match_lsf: bool (Default: True)
            When True (and ``smooth=True`` and ``use_continuum=False``),
            automatically match a finer literature template's LSF to the
            observed spectrum via Gaussian broadening before resampling.
        smoothing: float or None (Default: None)
            Optional multiplicative scaling factor applied to the
            GCV-selected spline smoothing penalty (``> 1`` smoother,
            ``< 1`` tighter). ``None`` uses automatic GCV selection.
        **kwargs:
            Optional extra keyword arguments recorded in spectrum smoothing
            metadata for backward compatibility.

        Returns
        -------
        A callable function of wavelength returning ``log10(sensitivity)`` if
        ``return_function`` is True.

        """

        if method not in ("interpolate", "pchip", "polynomial"):
            error_msg = f"{method} is not implemented."
            self.logger.critical(error_msg)
            raise NotImplementedError(error_msg)

        if use_continuum:
            raw_count = getattr(self.spectrum_oned, "count_continuum")
        else:
            raw_count = getattr(self.spectrum_oned, "count")

        raw_err = getattr(self.spectrum_oned, "count_err")
        raw_wave = getattr(self.spectrum_oned, "wave")
        exptime = getattr(self.spectrum_oned, "exptime")
        if exptime is None:
            exptime = 1.0

        wave, count, count_err = _clean_and_sort_obs(
            raw_wave, raw_count, raw_err
        )

        if extinction_func is not None:
            extinction = extinction_func(wave)
            airmass_factor = 10.0 ** ((extinction * (airmass - 1.0)) / 2.5)
            count = count * airmass_factor
            if count_err is not None:
                count_err = count_err * airmass_factor

        self.logger.info(
            (
                "The exposure time used for computing sensitivity curve "
                f"is {exptime} seconds."
            ),
        )

        obs_valid = _build_mask_valid(wave, count, mask_range, self.logger)

        std_wave_raw = np.asarray(self.standard_wave_true, dtype=float).ravel()
        std_flux_raw = np.asarray(
            self.standard_fluxmag_true, dtype=float
        ).ravel()
        std_bp_raw = getattr(self, "standard_bandpass", None)
        if std_bp_raw is not None:
            std_bp_arr = np.asarray(std_bp_raw, dtype=float).ravel()
            if std_bp_arr.size != std_wave_raw.size:
                std_bp_arr = None
        else:
            std_bp_arr = None

        std_good = (
            np.isfinite(std_wave_raw)
            & np.isfinite(std_flux_raw)
            & (std_flux_raw > 0.0)
        )
        std_wave = std_wave_raw[std_good]
        std_flux = std_flux_raw[std_good]
        std_bp = std_bp_arr[std_good] if std_bp_arr is not None else None
        std_wave, std_flux, std_bp = _sort_standard_arrays(
            std_wave, std_flux, std_bp
        )
        std_wave, std_flux, _, std_bp = _deduplicate_sorted(
            std_wave, std_flux, extra=std_bp
        )

        dw_obs = (
            float(np.nanmedian(np.diff(wave))) if wave.size > 1 else np.inf
        )
        if wave.size > 1 and std_wave.size > 1:
            in_overlap = (std_wave >= wave[0]) & (std_wave <= wave[-1])
            std_wave_ov = (
                std_wave[in_overlap]
                if int(np.sum(in_overlap)) >= 2
                else std_wave
            )
            dw_std = float(np.nanmedian(np.diff(std_wave_ov)))
        else:
            dw_std = np.inf

        if dw_obs < dw_std:
            if std_bp is None:
                if std_wave.size > 2:
                    bp_use = np.empty_like(std_wave)
                    bp_use[1:-1] = np.minimum(
                        std_wave[1:-1] - std_wave[:-2],
                        std_wave[2:] - std_wave[1:-1],
                    )
                    bp_use[0] = std_wave[1] - std_wave[0]
                    bp_use[-1] = std_wave[-1] - std_wave[-2]
                elif std_wave.size == 2:
                    bp_use = np.full_like(std_wave, std_wave[1] - std_wave[0])
                else:
                    bp_use = np.full_like(std_wave, max(dw_obs, 1.0))
            else:
                bp_use = std_bp

            standard_count, standard_err = _integrate_bandpasses(
                std_wave, bp_use, wave, count, count_err, obs_valid
            )
            standard_flux_true = std_flux
            standard_wave_true = std_wave
        else:
            if smooth and match_lsf and (not use_continuum):
                standard_flux_true, _ = _match_template_lsf(
                    wave, count, obs_valid, std_wave, std_flux
                )
            else:
                standard_flux_true = spectres(
                    wave, std_wave, std_flux, verbose=False
                )
            standard_count = np.where(obs_valid, count, np.nan)
            standard_err = count_err
            standard_wave_true = wave

        if smooth:
            self.spectrum_oned.add_smoothing(
                smooth, **(kwargs if kwargs is not None else {})
            )

        with np.errstate(divide="ignore", invalid="ignore"):
            sensitivity = standard_flux_true / (standard_count / exptime)
            ylog_all = np.log10(sensitivity)

        mask = (
            np.isfinite(standard_wave_true)
            & np.isfinite(ylog_all)
            & np.isfinite(standard_flux_true)
            & (standard_flux_true > 0.0)
        )
        sensitivity_masked = sensitivity[mask].copy()
        standard_wave_masked = standard_wave_true[mask].copy()
        standard_flux_masked = standard_flux_true[mask].copy()
        ylog = ylog_all[mask].copy()
        count_masked = standard_count[mask].copy()
        err_masked = (
            standard_err[mask].copy()
            if (
                standard_err is not None
                and standard_err.size == standard_wave_true.size
            )
            else None
        )

        m = standard_wave_masked.size
        if m < 2:
            const_val = float(ylog[0]) if m == 1 else np.nan

            def sensitivity_func(_x):
                arr = np.asarray(_x, dtype=float)
                if arr.ndim == 0:
                    return const_val
                return np.full(arr.shape, const_val, dtype=float)

        else:
            if err_masked is not None and np.any(
                np.isfinite(err_masked) & (err_masked > 0.0)
            ):
                sigma_y = np.where(
                    np.isfinite(err_masked) & (err_masked > 0.0),
                    err_masked
                    / (np.maximum(count_masked, 1e-30) * np.log(10.0)),
                    np.nan,
                )
                med_sig = float(np.nanmedian(sigma_y))
                sigma_y = np.where(np.isfinite(sigma_y), sigma_y, med_sig)
                w_base = 1.0 / (sigma_y * sigma_y + 0.002 * 0.002)
            else:
                w_base = np.ones(m, dtype=float)

            if smooth and m >= 25:
                log_f = np.log10(standard_flux_masked)
                df = np.gradient(log_f, standard_wave_masked)
                d2f = np.gradient(df, standard_wave_masked)
                s_df = max(1.4826 * float(np.median(np.abs(df))), 1e-5)
                s_d2f = max(1.4826 * float(np.median(np.abs(d2f))), 1e-6)
                grad_pen = 0.2 + 0.8 / (
                    1.0 + (df / (4.0 * s_df)) ** 2 + (d2f / (4.0 * s_d2f)) ** 2
                )
                w_base = w_base * grad_pen

            w_mean = float(np.mean(w_base))
            if np.isfinite(w_mean) and w_mean > 0.0:
                w_base = w_base / w_mean
            else:
                w_base = np.ones(m, dtype=float)

            if method == "interpolate":
                if smooth and m > 35:
                    sensitivity_func = _fit_adaptive_pspline(
                        standard_wave_masked,
                        ylog,
                        w_base,
                        k=k,
                        smoothing=smoothing,
                    )
                else:
                    sensitivity_func = _fit_pchip_sensitivity(
                        standard_wave_masked, ylog, k=k, robust=smooth
                    )
            elif method == "pchip":
                sensitivity_func = _fit_pchip_sensitivity(
                    standard_wave_masked, ylog, k=3, robust=smooth
                )
            else:
                sensitivity_func = _fit_chebyshev_sensitivity(
                    standard_wave_masked,
                    ylog,
                    w_base,
                    deg=sens_deg,
                    robust=smooth,
                )

        self.spectrum_oned.add_sensitivity(sensitivity_masked)
        self.spectrum_oned.add_literature_standard(
            standard_wave_masked, standard_flux_masked
        )

        # Add to each SpectrumOneD object
        self.spectrum_oned.add_sensitivity_func(sensitivity_func)

        if return_function:
            return sensitivity_func

    def add_sensitivity_func(self, sensitivity_func: Callable):
        """
        parameters
        ----------
        sensitivity_func: callable function
            Interpolated sensivity curve object (in unit of per second).

        """

        # Add to both science and standard spectrum_list
        self.spectrum_oned.add_sensitivity_func(
            sensitivity_func=sensitivity_func
        )
        self.spectrum_oned.add_literature_standard(
            self.standard_wave_true, self.standard_fluxmag_true
        )

    def save_sensitivity_func(self):
        """
        Saving the sensitivity function to disk, to be implemented.

        """

        pass

    def inspect_sensitivity(
        self,
        display: bool = True,
        renderer: str = "default",
        width: int = 1280,
        height: int = 720,
        return_jsonstring: bool = False,
        save_fig: bool = False,
        fig_type: str = "iframe+png",
        filename: str = None,
        open_iframe: bool = False,
        plot_library: str = None,
        return_figure: bool = False,
    ):
        """
        Display the computed sensitivity curve.

        Parameters
        ----------
        display: bool (Default: True)
            Set to True to display disgnostic plot.
        renderer: string (Default: 'default')
            plotly renderer options.
        width: int/float (Default: 1280)
            Number of pixels in the horizontal direction of the outputs
        height: int/float (Default: 720)
            Number of pixels in the vertical direction of the outputs
        return_jsonstring: bool (Default: False)
            set to True to return json string that can be rendered by Plotly
            in any support language.
        save_fig: bool (default: False)
            Save an image if set to True. Plotly uses the pio.write_html()
            or pio.write_image(). The support format types should be provided
            in fig_type.
        fig_type: string (default: 'iframe+png')
            Image type to be saved, choose from:
            jpg, png, svg, pdf and iframe. Delimiter is '+'.
        filename: str (Default: None)
            Filename for the output, all of them will share the same name but
            will have different extension.
        open_iframe: bool (Default: False)
            Open the iframe in the default browser if set to True.
        plot_library: str (Default: None)
            Choose between 'matplotlib' and 'plotly'. None uses the global
            setting, see plotting.set_plot_library(). The renderer,
            return_jsonstring, open_iframe and the 'iframe' fig_type are
            plotly-only.
        return_figure: bool (Default: False)
            Set to True to return the matplotlib or plotly figure object.

        Returns
        -------
        JSON strings if return_jsonstring is set to True (plotly only), the
        figure object if return_figure is set to True.

        """

        wave_literature = getattr(self.spectrum_oned, "wave_literature")
        flux_literature = getattr(self.spectrum_oned, "flux_literature")
        sensitivity = getattr(self.spectrum_oned, "sensitivity")
        sensitivity_func = getattr(self.spectrum_oned, "sensitivity_func")

        library = getattr(self.spectrum_oned, "library")
        target = getattr(self.spectrum_oned, "target")

        spec = FigureSpec(
            panels=[
                Panel(
                    traces=[
                        Trace(
                            kind="line",
                            x=wave_literature,
                            y=flux_literature,
                            color="royalblue",
                            width=4,
                            name="Count / s (Observed)",
                        ),
                        Trace(
                            kind="line",
                            x=wave_literature,
                            y=sensitivity,
                            color="firebrick",
                            width=4,
                            name="Sensitivity Curve",
                            secondary=True,
                        ),
                        Trace(
                            kind="line",
                            x=wave_literature,
                            y=10.0 ** sensitivity_func(wave_literature),
                            color="black",
                            width=2,
                            name="Best-fit Sensitivity Curve",
                            secondary=True,
                        ),
                    ],
                    xlabel="Wavelength / A",
                    ylabel="Count / s",
                    y2label="Sensitivity Curve",
                    y2scale="log",
                )
            ],
            title=library + ": " + target,
            width=width,
            height=height,
            scale_toggle=True,
        )
        fig = build_figure(spec, plot_library)

        return finalise_figure(
            fig,
            display=display,
            renderer=renderer,
            save_fig=save_fig,
            fig_type=fig_type,
            filename=filename,
            default_filename="senscurve",
            open_iframe=open_iframe,
            return_jsonstring=return_jsonstring,
            return_figure=return_figure,
        )

    def apply_flux_calibration(
        self,
        target_spectrum_oned: SpectrumOneD,
        inspect: bool = False,
        wave_min: float = None,
        wave_max: float = None,
        display: bool = False,
        renderer: str = "default",
        width: int = 1280,
        height: int = 720,
        return_jsonstring: bool = False,
        save_fig: bool = False,
        fig_type: str = "iframe+png",
        filename: str = None,
        open_iframe: bool = False,
        plot_library: str = None,
        return_figure: bool = False,
    ):
        """
        Apply the computed sensitivity curve. And resample the spectra to
        match the highest resolution (the smallest wavelength bin) part of the
        spectrum.

        Note: This function directly modify the *target_spectrum_oned*.

        Note 2: the wave_min and wave_max are for DISPLAY purpose only.

        Parameters
        ----------
        target_spectrum_oned: SpectrumOneD object
            The spectrum to be flux calibrated.
        inspect: bool (Default: False)
            Set to True to create/display/save figure
        wave_min: float (Default: None -> 3500)
            Minimum wavelength to display
        wave_max: float (Default: None -> 8500)
            Maximum wavelength to display
        display: bool (Default: False)
            Set to True to display disgnostic plot.
        renderer: string (Default: 'default')
            plotly renderer options.
        width: int/float (Default: 1280)
            Number of pixels in the horizontal direction of the outputs
        height: int/float (Default: 720)
            Number of pixels in the vertical direction of the outputs
        return_jsonstring: bool (Default: False)
            set to True to return json string that can be rendered by Plotly
            in any support language.
        save_fig: bool (default: False)
            Save an image if set to True. Plotly uses the pio.write_html()
            or pio.write_image(). The support format types should be provided
            in fig_type.
        fig_type: string (default: 'iframe+png')
            Image type to be saved, choose from:
            jpg, png, svg, pdf and iframe. Delimiter is '+'.
        filename: str (Default: None)
            Filename for the output, all of them will share the same name but
            will have different extension.
        open_iframe: bool (Default: False)
            Open the iframe in the default browser if set to True.
        plot_library: str (Default: None)
            Choose between 'matplotlib' and 'plotly'. None uses the global
            setting, see plotting.set_plot_library(). The renderer,
            return_jsonstring, open_iframe and the 'iframe' fig_type are
            plotly-only.
        return_figure: bool (Default: False)
            Set to True to return the matplotlib or plotly figure object.

        Returns
        -------
        JSON strings if return_jsonstring is set to True (plotly only), the
        figure object if return_figure is set to True.

        """

        self.target_spec_id = getattr(target_spectrum_oned, "spec_id")

        wave = getattr(target_spectrum_oned, "wave")
        count = getattr(target_spectrum_oned, "count")
        count_err = getattr(target_spectrum_oned, "count_err")
        count_sky = getattr(target_spectrum_oned, "count_sky")
        exptime = getattr(target_spectrum_oned, "exptime")
        if exptime is None:
            exptime = 1.0

        self.logger.info(
            f"The exposure time used for flux calibration is {exptime} seconds."
        )

        # apply the flux calibration
        sensitivity_func = getattr(self.spectrum_oned, "sensitivity_func")
        sensitivity = 10.0 ** sensitivity_func(wave) / exptime

        flux = sensitivity * count

        flux_err = None
        flux_sky = None
        if count_err is not None:
            flux_err = sensitivity * count_err

        if count_sky is not None:
            flux_sky = sensitivity * count_sky

        target_spectrum_oned.add_flux(flux, flux_err, flux_sky)
        target_spectrum_oned.add_sensitivity(sensitivity)
        # Add the rest of the flux calibration parameters
        target_spectrum_oned.merge(self.spectrum_oned)
        target_spectrum_oned.add_sensitivity_func(sensitivity_func)

        if wave_min is None:
            wave_min = 3500.0

        if wave_max is None:
            wave_max = 8500.0

        if inspect:
            wave_mask = (np.array(wave).reshape(-1) > wave_min) & (
                np.array(wave).reshape(-1) < wave_max
            )

            flux_low = (
                np.nanpercentile(np.array(flux).reshape(-1)[wave_mask], 5)
                / 1.5
            )
            flux_high = (
                np.nanpercentile(np.array(flux).reshape(-1)[wave_mask], 95)
                * 1.5
            )
            flux_mask = (np.array(flux).reshape(-1) > flux_low) & (
                np.array(flux).reshape(-1) < flux_high
            )
            flux_kept = np.array(flux).reshape(-1)[flux_mask]
            flux_kept = flux_kept[np.isfinite(flux_kept) & (flux_kept > 0)]
            if flux_kept.size > 0:
                flux_range = (flux_kept.min(), flux_kept.max())
            else:
                flux_range = None

            traces = [
                Trace(
                    kind="line",
                    x=wave,
                    y=flux,
                    color="royalblue",
                    name="Flux",
                )
            ]
            if flux_err is not None:
                traces.append(
                    Trace(
                        kind="line",
                        x=wave,
                        y=flux_err,
                        color="firebrick",
                        name="Flux Uncertainty",
                    )
                )

            if flux_sky is not None:
                traces.append(
                    Trace(
                        kind="line",
                        x=wave,
                        y=flux_sky,
                        color="orange",
                        name="Sky Flux",
                    )
                )

            spec = FigureSpec(
                panels=[
                    Panel(
                        traces=traces,
                        xlabel="Wavelength / A",
                        ylabel="Flux",
                        yscale="log",
                        xrange=(wave_min, wave_max),
                        yrange=flux_range,
                    )
                ],
                title="Log scale",
                width=width,
                height=height,
                scale_toggle=True,
            )
            fig = build_figure(spec, plot_library)

            if filename is not None:
                filename = (
                    _strip_known_extension(
                        filename, (".jpg", ".png", ".svg", ".pdf", ".iframe")
                    )
                    + "_"
                    + str(self.target_spec_id)
                )

            return finalise_figure(
                fig,
                display=display,
                renderer=renderer,
                save_fig=save_fig,
                fig_type=fig_type,
                filename=filename,
                default_filename="spectrum_" + str(self.target_spec_id),
                open_iframe=open_iframe,
                return_jsonstring=return_jsonstring,
                return_figure=return_figure,
            )

    def create_fits(
        self,
        output: str = "count+wavelength+sensitivity+flux",
        empty_primary_hdu: bool = True,
        recreate: bool = False,
    ):
        """
        Parameters
        ----------
        output: String
            Type of data to be saved, the order is fixed (in the order of
            the following description), but the options are flexible. The
            input strings are delimited by "+",

            count: 4 HDUs
                Count, uncertainty, sky, optimal flag, and weight (pixel)
            wavelength: 1 HDU
                Wavelength of each pixel
            sensitivity: 1 HDU
                Sensitivity (pixel)
            flux: 4 HDUs
                Flux, uncertainty, and sky

        empty_primary_hdu: bool (Default: True)
            Set to True to leave the Primary HDU blank (Default: True)
        recreate: bool (Default: False)
            Set to True to overwrite the FITS data and header.

        """

        # If flux is calibrated
        self.spectrum_oned.create_fits(
            output=output,
            empty_primary_hdu=empty_primary_hdu,
            recreate=recreate,
        )

    def save_fits(
        self,
        output: str = "count+wavelength+sensitivity+flux",
        filename: str = "fluxcal",
        empty_primary_hdu: bool = True,
        overwrite: bool = False,
        recreate: bool = False,
    ):
        """
        Save the reduced data to disk, with a choice of any combination of
        the data that are already present in the SpectrumOneD, see below the
        'output' parameters for details.

        Parameters
        ----------
        output: String
            Type of data to be saved, the order is fixed (in the order of
            the following description), but the options are flexible. The
            input strings are delimited by "+". Because a FluxCalibration
            only requires a subset of all the data, only a few data products
            are guaranteed to exist.

            count: 4 HDUs
                Count, uncertainty, sky, optimal flag, and weight (pixel)
            wavelength: 1 HDU
                Wavelength of each pixel
            sensitivity: 1 HDU
                Sensitivity (pixel)
            flux: 4 HDUs
                Flux, uncertainty, and sky

        filename: String
            Disk location to be written to. Default is at where the
            process/subprocess is execuated.
        empty_primary_hdu: bool (Default: True)
            Set to True to leave the Primary HDU blank (Default: True)
        overwrite: bool
            Default is False.
        recreate: bool (Default: False)
            Set to True to overwrite the FITS data and header.

        """

        # Fix the names and extensions
        filename = _strip_known_extension(
            filename, (".fits", ".fit", ".fts", ".csv")
        )
        if self.target_spec_id is not None:
            filename = filename + "_" + str(self.target_spec_id)

        self.spectrum_oned.save_fits(
            output=output,
            filename=filename,
            overwrite=overwrite,
            recreate=recreate,
            empty_primary_hdu=empty_primary_hdu,
        )

    def save_csv(
        self,
        output: str = "count+wavelength+sensitivity+flux",
        filename: str = "fluxcal",
        overwrite: bool = False,
        recreate: bool = False,
    ):
        """
        Save the reduced data to disk, with a choice of any combination of
        the data that are already present in the SpectrumOneD, see below the
        'output' parameters for details.

        Parameters
        ----------
        output: String
            Type of data to be saved, the order is fixed (in the order of
            the following description), but the options are flexible. The
            input strings are delimited by "+". Because a FluxCalibration
            only requires a subset of all the data, only a few data products
            are guaranteed to exist.

            count: 4 HDUs
                Count, uncertainty, sky, optimal flag, and weight (pixel)
            wavelength: 1 HDU
                Wavelength of each pixel
            sensitivity: 1 HDU
                Sensitivity (pixel)
            flux: 4 HDUs
                Flux, uncertainty, and sky

        filename: String (Default: None)
            Disk location to be written to. Default is at where the
            process/subprocess is execuated.
        overwrite: bool (Default: False)
            Set to True to allow overwriting the FITS data at the file
            destination.
        recreate: bool (Default: False)
            Set to True to regenerate the FITS data and header.

        """

        # Fix the names and extensions
        filename = _strip_known_extension(
            filename, (".fits", ".fit", ".fts", ".csv")
        )
        if self.target_spec_id is not None:
            filename = filename + "_" + str(self.target_spec_id)

        self.spectrum_oned.save_csv(
            output=output,
            filename=filename,
            overwrite=overwrite,
            recreate=recreate,
        )

    def get_spectrum_oned(self):
        """
        Return the spectrum_oned object.

        """

        return self.spectrum_oned
