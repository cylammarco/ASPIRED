#!/usr/bin/env python3
"""Compare flux calibration sensitivity curves between version <0.6 and >=0.6."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from aspired.flux_calibration import FluxCalibration, StandardLibrary
from aspired.spectrum_oneD import SpectrumOneD
from scipy import interpolate as itp
from scipy.ndimage import gaussian_filter1d
from spectresc import spectres
from statsmodels.nonparametric.smoothers_lowess import lowess

plt.switch_backend("Agg")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "docs" / "source" / "_static"
OBS_WAVE = np.linspace(3700.0, 8200.0, 950)
TELLURIC_BANDS = [(6850.0, 6960.0), (7580.0, 7700.0)]
BALMER_LINES = [
    (4102, r"H$\delta$"),
    (4340, r"H$\gamma$"),
    (4861, r"H$\beta$"),
    (6563, r"H$\alpha$"),
]

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _sens_smooth(wave):
    x = (wave - 5800.0) / 2000.0
    return 1e-16 * np.exp(
        0.8 * x**2 - 0.3 * x + 0.4 * np.exp(-(wave - 3700.0) / 350.0)
    )


def _sens_steep_dichroic(wave, width=40.0, step=0.45):
    return _sens_smooth(wave) * (
        1.0 + step / (1.0 + np.exp(-(wave - 5500.0) / width))
    )


def _sens_broad_box(wave):
    t1 = 1.0 / (1.0 + np.exp(-(wave - 4300.0) / 50.0))
    t2 = 1.0 / (1.0 + np.exp((wave - 7200.0) / 60.0))
    return 1e-16 * (0.25 + 1.5 * t1 * t2)


def _simulate_observation(
    lib,
    target,
    true_sens_fn,
    obs_wave=OBS_WAVE,
    obs_fwhm_a=15.0,
    noise_snr=100.0,
    wave_shift_a=0.0,
    add_telluric=True,
    add_h2o=False,
    add_cr=False,
    seed=42,
):
    sl = StandardLibrary(verbose=False)
    sl.load_standard(target, library=lib, ftype="flux")
    sw = sl.standard_wave_true
    sf = sl.standard_fluxmag_true

    fine_w = np.linspace(obs_wave[0] - 150.0, obs_wave[-1] + 150.0, 12000)
    fine_dw = fine_w[1] - fine_w[0]
    conv_f = gaussian_filter1d(
        np.interp(fine_w, sw, sf), (obs_fwhm_a / 2.355) / fine_dw
    )
    obs_f = np.interp(obs_wave + wave_shift_a, fine_w, conv_f)

    true_sens = true_sens_fn(obs_wave)
    obs_count = obs_f / true_sens
    if add_telluric:
        obs_count *= 1.0 - 0.35 * np.exp(
            -0.5 * ((obs_wave - 6875.0) / 18.0) ** 2
        )
        obs_count *= 1.0 - 0.60 * np.exp(
            -0.5 * ((obs_wave - 7610.0) / 25.0) ** 2
        )
    if add_h2o:
        obs_count *= 1.0 - 0.25 * np.exp(
            -0.5 * ((obs_wave - 7240.0) / 30.0) ** 2
        )

    rng = np.random.default_rng(seed)
    count_err = np.abs(obs_count) / noise_snr
    obs_count_noisy = obs_count + rng.normal(0.0, count_err)
    if add_cr:
        obs_count_noisy[300] *= 5.0
        obs_count_noisy[550] *= 0.1

    return obs_count_noisy, count_err, true_sens, sw


def legacy_get_sensitivity(
    wave,
    count,
    count_err,
    std_wave_true,
    std_flux_true,
    mask_range=TELLURIC_BANDS,
    mask_fit_order=1,
    mask_fit_size=3,
    smooth=True,
    k=3,
    exptime=1.0,
):
    """Reference ASPIRED version <0.6 sensitivity estimation."""
    w = np.array(wave, dtype=float, copy=True)
    c = np.array(count, dtype=float, copy=True)
    ce = (
        np.full_like(c, np.nan)
        if count_err is None
        else np.array(count_err, dtype=float, copy=True)
    )

    if mask_range is not None:
        for m in mask_range:
            if (m[0] < np.min(w)) or (m[1] > np.max(w)):
                continue
            left_end = int(max(np.where(w <= m[0])[0])) + 1
            left_start = max(0, int(left_end - mask_fit_size))
            right_start = int(min(np.where(w >= m[1])[0]))
            right_end = int(right_start + mask_fit_size) + 1
            wt = np.concatenate(
                (w[left_start:left_end], w[right_start:right_end])
            )
            ct = np.concatenate(
                (c[left_start:left_end], c[right_start:right_end])
            )
            fm = (~np.isnan(ct)) & (ct > 0.0) & np.isfinite(ct)
            coeff = np.polynomial.polynomial.polyfit(
                wt[fm], ct[fm], mask_fit_order
            )
            c[left_end:right_start] = np.polynomial.polynomial.polyval(
                w[left_end:right_start], coeff
            )

    if smooth:
        c = lowess(c, w, frac=0.1, return_sorted=False)

    if np.nanmedian(np.ediff1d(w)) < np.nanmedian(np.ediff1d(std_wave_true)):
        std_c, _ = spectres(
            np.asarray(std_wave_true).reshape(-1),
            w.reshape(-1),
            c.reshape(-1),
            ce.reshape(-1),
            verbose=False,
        )
        std_f = std_flux_true
        std_w = std_wave_true
    else:
        std_c = c
        std_f = spectres(
            w.reshape(-1),
            np.asarray(std_wave_true).reshape(-1),
            np.asarray(std_flux_true).reshape(-1),
            verbose=False,
        )
        std_w = w

    with np.errstate(divide="ignore", invalid="ignore"):
        sens = std_f / (std_c / exptime)
        ylog = np.log10(sens)
    mask = np.isfinite(ylog) & ~np.isnan(ylog)
    xm = np.asarray(std_w[mask], dtype=float).ravel()
    ym = np.asarray(ylog[mask], dtype=float).ravel()
    k_eff = min(k, len(xm) - 1)
    tck = itp.splrep(xm, ym, k=k_eff)

    def _fn(xq):
        return itp.splev(xq, tck)

    return _fn, xm, sens[mask]


def current_get_sensitivity(
    wave,
    count,
    count_err,
    lib=None,
    target=None,
    std_wave=None,
    std_flux=None,
    **kwargs,
):
    """ASPIRED version >=0.6 sensitivity estimation."""
    s1d = SpectrumOneD(verbose=False)
    s1d.add_wavelength(wave)
    s1d.add_count(count, count_err)
    fc = FluxCalibration(verbose=False)
    fc.from_spectrum_oned(s1d)
    if lib is not None and target is not None:
        fc.load_standard(target, library=lib)
    else:
        fc.standard_wave_true = std_wave
        fc.standard_fluxmag_true = std_flux
        fc.standard_bandpass = None
    fn = fc.get_sensitivity(return_function=True, **kwargs)
    return fn, s1d.wave_literature, s1d.sensitivity, fc


def shade_tellurics(ax, label=False):
    for idx, (lo, hi) in enumerate(TELLURIC_BANDS):
        ax.axvspan(
            lo,
            hi,
            color="#d9d9d9",
            alpha=0.55,
            zorder=0,
            label="Telluric mask" if (label and idx == 0) else None,
        )


def stats_str(prefix, err_pct, inside):
    e = np.abs(err_pct[inside])
    return (
        f"{prefix}: med={np.median(e):.2f}%  "
        f"p95={np.percentile(e, 95):.2f}%  "
        f"max={np.max(np.abs(err_pct)):.2f}%"
    )


def make_fig_absorption_features(output_dir: Path) -> Path:
    cases = [
        (
            "GD 71 (esowdstan, FWHM=15 Å)\nBroad WD Balmer lines",
            "esowdstan",
            "gd71",
            15.0,
        ),
        (
            "EG 274 (esoxshooter 0.1 Å, FWHM=18 Å)\n180x resolution mismatch",
            "esoxshooter",
            "eg274",
            18.0,
        ),
        (
            "Vega α Lyr (esowdstan, FWHM=14 Å)\nSharp Balmer jump + deep lines",
            "esowdstan",
            "alpha_lyr_004",
            14.0,
        ),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 9.8), sharex="col")
    fig.suptitle(
        "Flux Calibration on Standards with Sharp & Broad Absorption Features "
        "(v<0.6 vs v>=0.6)",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )

    for col, (title, lib, target, fwhm) in enumerate(cases):
        obs_c, obs_e, true_s, sw = _simulate_observation(
            lib, target, _sens_smooth, obs_fwhm_a=fwhm
        )
        sl = StandardLibrary(verbose=False)
        sl.load_standard(target, library=lib, ftype="flux")
        leg_fn, _, _ = legacy_get_sensitivity(
            OBS_WAVE,
            obs_c,
            obs_e,
            sl.standard_wave_true,
            sl.standard_fluxmag_true,
        )
        cur_fn, raw_w, raw_s, _ = current_get_sensitivity(
            OBS_WAVE, obs_c, obs_e, lib=lib, target=target
        )

        leg_s = 10.0 ** leg_fn(OBS_WAVE)
        cur_s = 10.0 ** cur_fn(OBS_WAVE)
        leg_err = (leg_s - true_s) / true_s * 100.0
        cur_err = (cur_s - true_s) / true_s * 100.0
        inside = (OBS_WAVE >= max(OBS_WAVE[0], sw[0]) + 50.0) & (
            OBS_WAVE <= min(OBS_WAVE[-1], sw[-1]) - 50.0
        )

        ax0 = axes[0, col]
        shade_tellurics(ax0, label=(col == 0))
        in_sw = (sl.standard_wave_true >= OBS_WAVE[0]) & (
            sl.standard_wave_true <= OBS_WAVE[-1]
        )
        sf_norm = sl.standard_fluxmag_true[in_sw] / np.nanmedian(
            sl.standard_fluxmag_true[in_sw]
        )
        oc_norm = obs_c / np.nanmedian(obs_c)
        ax0.plot(
            sl.standard_wave_true[in_sw],
            sf_norm,
            color="#666666",
            lw=1.0,
            alpha=0.8,
            label="Literature template (norm.)",
        )
        ax0.plot(
            OBS_WAVE,
            oc_norm,
            color="#1f77b4",
            lw=1.1,
            alpha=0.85,
            label="Observed counts (norm.)",
        )
        for lam, lbl in BALMER_LINES:
            ax0.axvline(lam, color="#9467bd", ls=":", lw=0.8, alpha=0.65)
            ax0.text(
                lam,
                0.96,
                lbl,
                transform=ax0.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7.5,
                color="#6a3d9a",
            )
        ax0.set_title(title)
        if col == 0:
            ax0.set_ylabel("Normalized Flux / Count")
            ax0.legend(loc="lower right", frameon=True, framealpha=0.9)

        ax1 = axes[1, col]
        shade_tellurics(ax1)
        ax1.plot(
            raw_w,
            raw_s,
            ".",
            color="#bbbbbb",
            ms=2.2,
            alpha=0.6,
            label="Matched raw S(λ)",
            zorder=1,
        )
        ax1.plot(
            OBS_WAVE,
            leg_s,
            color="#d62728",
            lw=1.4,
            alpha=0.85,
            label="Version <0.6 (LOWESS + splrep)",
            zorder=2,
        )
        ax1.plot(
            OBS_WAVE,
            cur_s,
            color="#0055cc",
            lw=1.9,
            label="Version >=0.6 (adaptive P-spline)",
            zorder=4,
        )
        ax1.plot(
            OBS_WAVE,
            true_s,
            "k--",
            lw=1.3,
            label="Ground truth S(λ)",
            zorder=5,
        )
        ax1.set_yscale("log")
        if col == 0:
            ax1.set_ylabel("Sensitivity S(λ)\n[erg cm⁻² s⁻¹ Å⁻¹ / (ct s⁻¹)]")
            ax1.legend(loc="upper center", frameon=True, framealpha=0.9)

        ax2 = axes[2, col]
        shade_tellurics(ax2)
        ax2.axhspan(-2.0, 2.0, color="#c7e9c0", alpha=0.45, label="±2% band")
        ax2.axhline(0.0, color="k", lw=0.8, ls="--")
        ax2.plot(
            OBS_WAVE,
            leg_err,
            color="#d62728",
            lw=1.2,
            alpha=0.85,
            label="v<0.6 error",
        )
        ax2.plot(
            OBS_WAVE,
            cur_err,
            color="#0055cc",
            lw=1.7,
            label="v>=0.6 error",
        )
        ax2.set_ylim(-55, 25)
        ax2.set_xlabel("Wavelength (Å)")
        if col == 0:
            ax2.set_ylabel("Relative Error (%)")
            ax2.legend(loc="lower left", frameon=True, framealpha=0.9)
        ax2.text(
            0.02,
            0.04 if col != 0 else 0.72,
            stats_str("v<0.6 ", leg_err, inside)
            + "\n"
            + stats_str("v>=0.6", cur_err, inside),
            transform=ax2.transAxes,
            fontsize=8.0,
            family="monospace",
            va="bottom",
            bbox=dict(
                boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92
            ),
        )

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out = output_dir / "fig_09_sensitivity_absorption_features.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig_rapid_edges(output_dir: Path) -> Path:
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 9.8), sharex="col")
    fig.suptitle(
        "Coping with Rapid Changes at Edges of Broad Features "
        "(v<0.6 vs v>=0.6)",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )

    sw_syn = np.linspace(3400.0, 8600.0, 5201)
    trough = 1.0 - 0.55 / (
        (1.0 + np.exp(-(sw_syn - 5700.0) / 12.0))
        * (1.0 + np.exp((sw_syn - 5950.0) / 12.0))
    )
    lines = np.ones_like(sw_syn)
    for lam0, depth, sigl in (
        (4102.0, 0.50, 4.0),
        (4340.0, 0.60, 5.0),
        (4861.0, 0.65, 5.0),
        (5175.0, 0.40, 3.0),
        (6563.0, 0.70, 5.0),
        (7065.0, 0.40, 3.0),
    ):
        lines *= 1.0 - depth * np.exp(-0.5 * ((sw_syn - lam0) / sigl) ** 2)
    sf_syn = 1e-13 * (sw_syn / 5500.0) ** (-2.0) * trough * lines
    conv_syn = gaussian_filter1d(
        sf_syn, (16.0 / 2.355) / (sw_syn[1] - sw_syn[0])
    )
    obs_f_syn = np.interp(OBS_WAVE + 2.0, sw_syn, conv_syn)
    true_s_syn = _sens_steep_dichroic(OBS_WAVE)
    obs_c_syn = obs_f_syn / true_s_syn
    obs_c_syn *= 1.0 - 0.5 * np.exp(-0.5 * ((OBS_WAVE - 7610.0) / 25.0) ** 2)
    rng = np.random.default_rng(7)
    obs_e_syn = np.abs(obs_c_syn) / 80.0
    obs_cn_syn = obs_c_syn + rng.normal(0.0, obs_e_syn)

    sl_gd = StandardLibrary(verbose=False)
    sl_gd.load_standard("gd71", library="esowdstan", ftype="flux")

    obs_c1, obs_e1, true_s1, _ = _simulate_observation(
        "esowdstan", "gd71", _sens_broad_box
    )
    obs_c2, obs_e2, true_s2, _ = _simulate_observation(
        "esowdstan",
        "gd71",
        lambda w: _sens_steep_dichroic(w, width=20.0, step=0.60),
    )

    specs = [
        (
            "Broad Passband with Steep 50–60 Å Edges\n"
            "(GD 71 + flat-top response)",
            OBS_WAVE,
            obs_c1,
            obs_e1,
            true_s1,
            sl_gd.standard_wave_true,
            sl_gd.standard_fluxmag_true,
            "esowdstan",
            "gd71",
            (-45, 70),
        ),
        (
            "Ultra-Steep 20 Å Dichroic Step (+60%)\n"
            "(GD 71 + sharp instrumental step)",
            OBS_WAVE,
            obs_c2,
            obs_e2,
            true_s2,
            sl_gd.standard_wave_true,
            sl_gd.standard_fluxmag_true,
            "esowdstan",
            "gd71",
            (-40, 30),
        ),
        (
            "Narrow Lines + Broad 250 Å Steep-Edge Trough\n"
            "(+2 Å wave shift + 40 Å dichroic)",
            OBS_WAVE,
            obs_cn_syn,
            obs_e_syn,
            true_s_syn,
            sw_syn,
            sf_syn,
            None,
            None,
            (-72, 35),
        ),
    ]

    for col, (
        title,
        w,
        oc,
        oe,
        ts,
        sw,
        sf,
        lib,
        target,
        ylim_err,
    ) in enumerate(specs):
        leg_fn, _, _ = legacy_get_sensitivity(w, oc, oe, sw, sf)
        cur_fn, raw_w, raw_s, _ = current_get_sensitivity(
            w, oc, oe, lib=lib, target=target, std_wave=sw, std_flux=sf
        )
        leg_s = 10.0 ** leg_fn(w)
        cur_s = 10.0 ** cur_fn(w)
        leg_err = (leg_s - ts) / ts * 100.0
        cur_err = (cur_s - ts) / ts * 100.0
        inside = (w >= w[0] + 50.0) & (w <= w[-1] - 50.0)

        ax0 = axes[0, col]
        shade_tellurics(ax0, label=(col == 0))
        in_sw = (sw >= w[0]) & (sw <= w[-1])
        ax0.plot(
            sw[in_sw],
            sf[in_sw] / np.nanmedian(sf[in_sw]),
            color="#666666",
            lw=1.0,
            alpha=0.8,
            label="Literature template (norm.)",
        )
        ax0.plot(
            w,
            oc / np.nanmedian(oc),
            color="#1f77b4",
            lw=1.1,
            alpha=0.85,
            label="Observed counts (norm.)",
        )
        if col == 2:
            ax0.axvspan(
                5700,
                5950,
                color="#ffe0b2",
                alpha=0.5,
                label="250 Å steep-edge trough",
            )
        ax0.set_title(title)
        if col == 0:
            ax0.set_ylabel("Normalized Flux / Count")
            ax0.legend(loc="upper right", frameon=True, framealpha=0.9)
        elif col == 2:
            ax0.legend(loc="upper right", frameon=True, framealpha=0.9)

        ax1 = axes[1, col]
        shade_tellurics(ax1)
        ax1.plot(
            raw_w,
            raw_s,
            ".",
            color="#bbbbbb",
            ms=2.2,
            alpha=0.6,
            label="Matched raw S(λ)",
        )
        ax1.plot(
            w, leg_s, color="#d62728", lw=1.4, alpha=0.85, label="Version <0.6"
        )
        ax1.plot(w, cur_s, color="#0055cc", lw=1.9, label="Version >=0.6")
        ax1.plot(w, ts, "k--", lw=1.3, label="Ground truth S(λ)")
        ax1.set_yscale("log")
        if col == 0:
            ax1.set_ylabel("Sensitivity S(λ)\n[erg cm⁻² s⁻¹ Å⁻¹ / (ct s⁻¹)]")
            ax1.legend(loc="lower center", frameon=True, framealpha=0.9)

        ax2 = axes[2, col]
        shade_tellurics(ax2)
        ax2.axhspan(-2.0, 2.0, color="#c7e9c0", alpha=0.45, label="±2% band")
        ax2.axhline(0.0, color="k", lw=0.8, ls="--")
        ax2.plot(
            w,
            leg_err,
            color="#d62728",
            lw=1.2,
            alpha=0.85,
            label="v<0.6 error",
        )
        ax2.plot(w, cur_err, color="#0055cc", lw=1.7, label="v>=0.6 error")
        ax2.set_ylim(*ylim_err)
        ax2.set_xlabel("Wavelength (Å)")
        if col == 0:
            ax2.set_ylabel("Relative Error (%)")
            ax2.legend(loc="upper right", frameon=True, framealpha=0.9)
        ax2.text(
            0.02,
            0.04,
            stats_str("v<0.6 ", leg_err, inside)
            + "\n"
            + stats_str("v>=0.6", cur_err, inside),
            transform=ax2.transAxes,
            fontsize=8.0,
            family="monospace",
            va="bottom",
            bbox=dict(
                boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92
            ),
        )

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out = output_dir / "fig_10_sensitivity_rapid_edges.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig_real_sprat(output_dir: Path) -> Path:
    data_dir = ROOT / "test" / "test_data"
    w = np.loadtxt(
        data_dir / "test_full_run_standard_wavelength.csv", skiprows=1
    )
    c_std = np.loadtxt(
        data_dir / "test_full_run_standard_count.csv",
        delimiter=",",
        skiprows=1,
    )[:, 0]
    c_sci = np.loadtxt(
        data_dir / "test_full_run_science_0_count.csv",
        delimiter=",",
        skiprows=1,
    )[:, 0]

    sl = StandardLibrary(verbose=False)
    sl.load_standard("hiltner102", library="ingsto", ftype="flux")

    leg_sm_fn, _, _ = legacy_get_sensitivity(
        w,
        c_std,
        None,
        sl.standard_wave_true,
        sl.standard_fluxmag_true,
        smooth=True,
    )
    leg_raw_fn, _, _ = legacy_get_sensitivity(
        w,
        c_std,
        None,
        sl.standard_wave_true,
        sl.standard_fluxmag_true,
        smooth=False,
    )
    cur_itp_fn, cur_w, cur_s_pts, _ = current_get_sensitivity(
        w, c_std, None, lib="ingsto", target="hiltner102", method="interpolate"
    )
    cur_poly_fn, _, _, _ = current_get_sensitivity(
        w,
        c_std,
        None,
        lib="ingsto",
        target="hiltner102",
        method="polynomial",
        sens_deg=11,
    )

    c_lowess = lowess(c_std, w, frac=0.1, return_sorted=False)
    s_leg_sm = 10.0 ** leg_sm_fn(w)
    s_leg_raw = 10.0 ** leg_raw_fn(w)
    s_cur_itp = 10.0 ** cur_itp_fn(w)
    s_cur_poly = 10.0 ** cur_poly_fn(w)

    fig = plt.figure(figsize=(14.5, 10.2))
    gs = fig.add_gridspec(
        3, 2, height_ratios=[1.0, 1.15, 1.05], hspace=0.33, wspace=0.22
    )
    fig.suptitle(
        "Real SPRAT Test Data: Hiltner 102 (ingsto) Sensitivity & "
        "Calibrated Spectra (v<0.6 vs v>=0.6)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    ax1 = fig.add_subplot(gs[0, :])
    shade_tellurics(ax1, label=True)
    for idx, (wc, bp) in enumerate(
        zip(sl.standard_wave_true, sl.standard_bandpass)
    ):
        if w[0] - 20 <= wc <= w[-1] + 20:
            is_rescued = abs(wc - 8090.0) < 1.0 or abs(wc - 3704.0) < 1.0
            ax1.axvspan(
                wc - 0.5 * bp,
                wc + 0.5 * bp,
                color="#a6cee3" if not is_rescued else "#fdbf6f",
                alpha=0.45 if not is_rescued else 0.75,
                label=(
                    "ingsto 49/98 Å bandpasses"
                    if idx == 10
                    else (
                        "Rescued edge bandpasses (3704, 8090 Å)"
                        if abs(wc - 8090.0) < 1.0
                        else None
                    )
                ),
            )
    ax1.plot(
        w, c_std, color="#1f77b4", lw=1.2, label="Observed SPRAT Hiltner 102"
    )
    ax1.plot(
        w,
        c_lowess,
        color="#d62728",
        lw=1.4,
        ls="--",
        label="v<0.6 LOWESS(frac=0.1) — washes out Hα/Hβ & biases blue cutoff",
    )
    ax1.set_xlim(w[0] - 30, w[-1] + 30)
    ax1.set_ylabel("Count")
    ax1.set_title(
        "Observed Standard Spectrum & Literature Bandpasses "
        "(overlap integration avoids Balmer/telluric lines)"
    )
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    ax2 = fig.add_subplot(gs[1, :])
    shade_tellurics(ax2)
    ax2.plot(
        w,
        s_leg_sm,
        color="#d62728",
        lw=1.6,
        label="Version <0.6 (smooth=True) — cubic extrapolation blow-up",
    )
    ax2.plot(
        w,
        s_leg_raw,
        color="#ff7f0e",
        lw=1.2,
        ls=":",
        label="Version <0.6 (smooth=False) — 250x blue-edge blow-up",
    )
    ax2.plot(
        w,
        s_cur_itp,
        color="#0055cc",
        lw=2.1,
        label="Version >=0.6 (method='interpolate', PCHIP + linear extrap)",
    )
    ax2.plot(
        w,
        s_cur_poly,
        color="#2ca02c",
        lw=1.5,
        ls="--",
        label="Version >=0.6 (method='polynomial', Chebyshev deg=11)",
    )
    ax2.scatter(
        cur_w,
        cur_s_pts,
        color="black",
        s=34,
        zorder=6,
        label=f"Bandpass-integrated knots (n={len(cur_w)}, 3704–8090 Å)",
    )
    ax2.set_yscale("log")
    ax2.set_ylim(2e-16, 1e-10)
    ax2.set_xlim(w[0] - 30, w[-1] + 30)
    ax2.set_ylabel("Sensitivity S(λ)\n[erg cm⁻² s⁻¹ Å⁻¹ / ct]")
    ax2.set_xlabel("Wavelength (Å)")
    ax2.set_title("Sensitivity Function Comparison on Real SPRAT Hiltner 102")
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92)

    ax3 = fig.add_subplot(gs[2, 0])
    shade_tellurics(ax3)
    in_lit = (sl.standard_wave_true >= w[0]) & (sl.standard_wave_true <= w[-1])
    ax3.plot(
        w,
        s_leg_sm * c_std,
        color="#d62728",
        lw=1.1,
        alpha=0.85,
        label="Calibrated (v<0.6)",
    )
    ax3.plot(
        w,
        s_cur_itp * c_std,
        color="#0055cc",
        lw=1.3,
        label="Calibrated (v>=0.6)",
    )
    ax3.scatter(
        sl.standard_wave_true[in_lit],
        sl.standard_fluxmag_true[in_lit],
        marker="*",
        s=65,
        color="black",
        zorder=6,
        label="Literature Hiltner 102 (Stone 1977)",
    )
    ax3.set_yscale("log")
    ax3.set_ylim(4e-14, 2e-12)
    ax3.set_xlim(3950, w[-1] + 30)
    ax3.set_xlabel("Wavelength (Å)")
    ax3.set_ylabel("Flux [erg cm⁻² s⁻¹ Å⁻¹]")
    ax3.set_title("Calibrated Hiltner 102 vs Literature (4000–8165 Å)")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax4 = fig.add_subplot(gs[2, 1])
    shade_tellurics(ax4)
    ax4.plot(
        w,
        np.maximum(s_leg_sm * c_sci, 1e-20),
        color="#d62728",
        lw=1.1,
        alpha=0.85,
        label="LHS 6328 calibrated (v<0.6)",
    )
    ax4.plot(
        w,
        np.maximum(s_cur_itp * c_sci, 1e-20),
        color="#0055cc",
        lw=1.3,
        label="LHS 6328 calibrated (v>=0.6)",
    )
    ax4.set_yscale("log")
    ax4.set_ylim(5e-17, 5e-14)
    ax4.set_xlim(4000, w[-1] + 30)
    ax4.set_xlabel("Wavelength (Å)")
    ax4.set_ylabel("Flux [erg cm⁻² s⁻¹ Å⁻¹]")
    ax4.set_title(
        "Calibrated Science Spectrum LHS 6328 (red-edge blow-up fixed)"
    )
    ax4.legend(loc="lower right", frameon=True, framealpha=0.92)

    out = output_dir / "fig_11_sensitivity_sprat_hiltner102.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig_robustness(output_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6), sharex=True)
    fig.suptitle(
        "Robustness Stress Tests & Fitting Method Comparison (v<0.6 vs v>=0.6)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    sl_gd = StandardLibrary(verbose=False)
    sl_gd.load_standard("gd71", library="esowdstan", ftype="flux")
    inside = (OBS_WAVE >= OBS_WAVE[0] + 50.0) & (
        OBS_WAVE <= OBS_WAVE[-1] - 50.0
    )

    # (a) 3 A wavelength shift
    ax = axes[0, 0]
    obs_c, obs_e, true_s, _ = _simulate_observation(
        "esowdstan", "gd71", _sens_smooth, wave_shift_a=3.0
    )
    leg_fn, _, _ = legacy_get_sensitivity(
        OBS_WAVE,
        obs_c,
        obs_e,
        sl_gd.standard_wave_true,
        sl_gd.standard_fluxmag_true,
    )
    cur_fn, raw_w, raw_s, _ = current_get_sensitivity(
        OBS_WAVE, obs_c, obs_e, lib="esowdstan", target="gd71"
    )
    raw_err = (raw_s - _sens_smooth(raw_w)) / _sens_smooth(raw_w) * 100.0
    leg_err = (10.0 ** leg_fn(OBS_WAVE) - true_s) / true_s * 100.0
    cur_err = (10.0 ** cur_fn(OBS_WAVE) - true_s) / true_s * 100.0
    shade_tellurics(ax)
    ax.axhspan(-2, 2, color="#c7e9c0", alpha=0.45)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.plot(
        raw_w,
        raw_err,
        ".",
        color="#bbbbbb",
        ms=2.0,
        alpha=0.6,
        label="Raw matched error",
    )
    ax.plot(
        OBS_WAVE,
        leg_err,
        color="#d62728",
        lw=1.2,
        alpha=0.85,
        label="Version <0.6",
    )
    ax.plot(OBS_WAVE, cur_err, color="#0055cc", lw=1.8, label="Version >=0.6")
    ax.set_ylim(-35, 22)
    ax.set_ylabel("Relative Error (%)")
    ax.set_title(
        "(a) GD 71 + 3 Å Wavelength Offset (bipolar spikes suppressed)"
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.text(
        0.02,
        0.04,
        stats_str("v<0.6 ", leg_err, inside)
        + "\n"
        + stats_str("v>=0.6", cur_err, inside),
        transform=ax.transAxes,
        fontsize=8.0,
        family="monospace",
        bbox=dict(
            boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92
        ),
    )

    # (b) Low SNR = 15
    ax = axes[0, 1]
    obs_c, obs_e, true_s, _ = _simulate_observation(
        "esowdstan", "gd71", _sens_smooth, noise_snr=15.0
    )
    leg_fn, _, _ = legacy_get_sensitivity(
        OBS_WAVE,
        obs_c,
        obs_e,
        sl_gd.standard_wave_true,
        sl_gd.standard_fluxmag_true,
    )
    cur_fn, raw_w, raw_s, _ = current_get_sensitivity(
        OBS_WAVE, obs_c, obs_e, lib="esowdstan", target="gd71"
    )
    raw_err = (raw_s - _sens_smooth(raw_w)) / _sens_smooth(raw_w) * 100.0
    leg_err = (10.0 ** leg_fn(OBS_WAVE) - true_s) / true_s * 100.0
    cur_err = (10.0 ** cur_fn(OBS_WAVE) - true_s) / true_s * 100.0
    shade_tellurics(ax)
    ax.axhspan(-2, 2, color="#c7e9c0", alpha=0.45)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.plot(
        raw_w,
        raw_err,
        ".",
        color="#bbbbbb",
        ms=2.0,
        alpha=0.5,
        label="Raw noisy S(λ)",
    )
    ax.plot(
        OBS_WAVE,
        leg_err,
        color="#d62728",
        lw=1.2,
        alpha=0.85,
        label="Version <0.6",
    )
    ax.plot(OBS_WAVE, cur_err, color="#0055cc", lw=1.8, label="Version >=0.6")
    ax.set_ylim(-35, 25)
    ax.set_title("(b) Low S/N Observation (GD 71, SNR = 15)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.text(
        0.02,
        0.04,
        stats_str("v<0.6 ", leg_err, inside)
        + "\n"
        + stats_str("v>=0.6", cur_err, inside),
        transform=ax.transAxes,
        fontsize=8.0,
        family="monospace",
        bbox=dict(
            boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92
        ),
    )

    # (c) Unmasked cosmic rays + H2O telluric band
    ax = axes[1, 0]
    obs_c, obs_e, true_s, _ = _simulate_observation(
        "esowdstan", "gd71", _sens_smooth, add_h2o=True, add_cr=True
    )
    leg_fn, _, _ = legacy_get_sensitivity(
        OBS_WAVE,
        obs_c,
        obs_e,
        sl_gd.standard_wave_true,
        sl_gd.standard_fluxmag_true,
    )
    cur_fn, raw_w, raw_s, _ = current_get_sensitivity(
        OBS_WAVE, obs_c, obs_e, lib="esowdstan", target="gd71"
    )
    raw_err = (raw_s - _sens_smooth(raw_w)) / _sens_smooth(raw_w) * 100.0
    leg_err = (10.0 ** leg_fn(OBS_WAVE) - true_s) / true_s * 100.0
    cur_err = (10.0 ** cur_fn(OBS_WAVE) - true_s) / true_s * 100.0
    shade_tellurics(ax)
    ax.axvspan(
        7170, 7310, color="#ffe0b2", alpha=0.5, label="Unmasked H₂O band"
    )
    ax.axhspan(-2, 2, color="#c7e9c0", alpha=0.45)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.plot(
        raw_w,
        np.clip(raw_err, -45, 45),
        ".",
        color="#bbbbbb",
        ms=2.0,
        alpha=0.6,
        label="Raw S(λ) (clipped)",
    )
    ax.plot(
        OBS_WAVE,
        leg_err,
        color="#d62728",
        lw=1.2,
        alpha=0.85,
        label="Version <0.6",
    )
    ax.plot(OBS_WAVE, cur_err, color="#0055cc", lw=1.8, label="Version >=0.6")
    ax.axvline(
        OBS_WAVE[300],
        color="#9467bd",
        ls=":",
        lw=0.9,
        label="Injected CRs (5x & 0.1x)",
    )
    ax.axvline(OBS_WAVE[550], color="#9467bd", ls=":", lw=0.9)
    ax.set_ylim(-35, 38)
    ax.set_xlabel("Wavelength (Å)")
    ax.set_ylabel("Relative Error (%)")
    ax.set_title("(c) Unmasked Cosmic Rays (5x, 0.1x) + Unmasked H₂O Band")
    ax.legend(
        loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.8
    )
    ax.text(
        0.02,
        0.04,
        stats_str("v<0.6 ", leg_err, inside)
        + "\n"
        + stats_str("v>=0.6", cur_err, inside),
        transform=ax.transAxes,
        fontsize=8.0,
        family="monospace",
        bbox=dict(
            boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92
        ),
    )

    # (d) Method comparison on GD 71 + 40 A dichroic
    ax = axes[1, 1]
    obs_c, obs_e, true_s, _ = _simulate_observation(
        "esowdstan", "gd71", _sens_steep_dichroic
    )
    fn_itp, _, _, _ = current_get_sensitivity(
        OBS_WAVE,
        obs_c,
        obs_e,
        lib="esowdstan",
        target="gd71",
        method="interpolate",
    )
    fn_pch, _, _, _ = current_get_sensitivity(
        OBS_WAVE, obs_c, obs_e, lib="esowdstan", target="gd71", method="pchip"
    )
    fn_pol, _, _, _ = current_get_sensitivity(
        OBS_WAVE,
        obs_c,
        obs_e,
        lib="esowdstan",
        target="gd71",
        method="polynomial",
        sens_deg=7,
    )
    e_itp = (10.0 ** fn_itp(OBS_WAVE) - true_s) / true_s * 100.0
    e_pch = (10.0 ** fn_pch(OBS_WAVE) - true_s) / true_s * 100.0
    e_pol = (10.0 ** fn_pol(OBS_WAVE) - true_s) / true_s * 100.0
    shade_tellurics(ax)
    ax.axhspan(-2, 2, color="#c7e9c0", alpha=0.45)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.plot(
        OBS_WAVE,
        e_pol,
        color="#2ca02c",
        lw=1.3,
        ls="--",
        label="polynomial (Chebyshev deg=7)",
    )
    ax.plot(
        OBS_WAVE,
        e_pch,
        color="#ff7f0e",
        lw=1.1,
        alpha=0.8,
        label="pchip (shape-preserving)",
    )
    ax.plot(
        OBS_WAVE,
        e_itp,
        color="#0055cc",
        lw=1.9,
        label="interpolate (adaptive P-spline, default)",
    )
    ax.set_ylim(-15, 15)
    ax.set_xlabel("Wavelength (Å)")
    ax.set_title("(d) Version >=0.6 Fitting Methods on GD 71 + 40 Å Dichroic")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.text(
        0.02,
        0.04,
        stats_str("interp", e_itp, inside)
        + "\n"
        + stats_str("pchip ", e_pch, inside)
        + "\n"
        + stats_str("poly7 ", e_pol, inside),
        transform=ax.transAxes,
        fontsize=7.8,
        family="monospace",
        bbox=dict(
            boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92
        ),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = output_dir / "fig_12_sensitivity_robustness.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate sensitivity-curve comparison plots (v<0.6 vs v>=0.6)."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory where PNG figures will be written.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for builder in (
        make_fig_absorption_features,
        make_fig_rapid_edges,
        make_fig_real_sprat,
        make_fig_robustness,
    ):
        path = builder(args.output_dir)
        print(f"Wrote {path} ({path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
