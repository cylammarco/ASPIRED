# -*- coding: utf-8 -*-
import os

import numpy as np
import pytest
from aspired.flux_calibration import (
    FluxCalibration,
    StandardLibrary,
    _compute_bin_edges,
    _deduplicate_sorted,
    _fit_pchip_sensitivity,
    _normalize_mask_ranges,
)
from aspired.spectrum_oneD import SpectrumOneD
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.realpath(__file__))
OBS_WAVE = np.linspace(3700.0, 8200.0, 950)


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
    fine_f = np.interp(fine_w, sw, sf)
    conv_f = gaussian_filter1d(fine_f, (obs_fwhm_a / 2.355) / fine_dw)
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


def _run_fluxcal(
    obs_wave,
    obs_count,
    count_err,
    lib,
    target,
    **kwargs,
):
    s1d = SpectrumOneD(verbose=False)
    s1d.add_wavelength(obs_wave)
    s1d.add_count(obs_count, count_err)
    fc = FluxCalibration(verbose=False)
    fc.from_spectrum_oned(s1d)
    fc.load_standard(target, library=lib)
    sfunc = fc.get_sensitivity(return_function=True, **kwargs)
    return sfunc, fc, s1d


class TestStandardCatalogBandpassAndSorting:
    def test_all_catalog_entries_sorted_with_valid_bandpass(self):
        sl = StandardLibrary(verbose=False)
        entries = {}
        for desig, libs in sl.designation_to_lib_filename.items():
            for lib, fn in libs.items():
                entries.setdefault((lib, fn), desig)

        for (lib, _), desig in entries.items():
            sl.library = lib
            sl.designation = desig
            for ftype in ("flux", "mag"):
                sl.ftype = ftype
                if lib.startswith("ing"):
                    sl._get_ing_standard()
                elif lib.startswith("iraf"):
                    sl._get_iraf_standard()
                else:
                    sl._get_eso_standard()
                sw = sl.standard_wave_true
                sf = sl.standard_fluxmag_true
                bp = sl.standard_bandpass
                assert sw.size > 0
                assert np.all(np.isfinite(sw))
                assert np.all(np.isfinite(sf))
                assert np.all(np.diff(sw) >= 0.0), (lib, desig, ftype)
                if bp is not None:
                    assert bp.shape == sw.shape
                    assert np.all(np.isfinite(bp)) and np.all(bp > 0.0)

    def test_specific_bandpass_values_and_monotonic_hz43(self):
        sl = StandardLibrary(verbose=False)
        sl.load_standard("hz43", library="ingoke", ftype="flux")
        assert np.all(np.diff(sl.standard_wave_true) >= 0.0)

        sl.load_standard("hiltner102", library="ingsto", ftype="flux")
        assert sl.standard_bandpass is not None
        assert np.allclose(
            sl.standard_bandpass[sl.standard_wave_true <= 5263.0], 49.0
        )
        assert np.allclose(
            sl.standard_bandpass[sl.standard_wave_true > 5263.0], 98.0
        )

        sl.load_standard("hiltner102", library="irafiidscal", ftype="flux")
        assert sl.standard_bandpass is not None
        assert np.allclose(
            sl.standard_bandpass[sl.standard_wave_true <= 5263.0], 49.0
        )
        assert np.allclose(
            sl.standard_bandpass[sl.standard_wave_true > 5263.0], 98.0
        )

        sl.load_standard("eg274", library="esoctiostan", ftype="flux")
        assert sl.standard_bandpass is not None
        assert np.allclose(sl.standard_bandpass, 50.0)

        sl.load_standard("eg274", library="esoxshooter", ftype="flux")
        assert sl.standard_bandpass is None


class TestSharpAndBroadFeaturesAccuracy:
    @pytest.mark.parametrize(
        "lib,target,fwhm",
        [
            ("esowdstan", "gd71", 15.0),
            ("esoxshooter", "eg274", 18.0),
            ("esohststan", "feige110", 15.0),
            ("esowdstan", "alpha_lyr_004", 14.0),
        ],
    )
    def test_resolved_standards_with_sharp_and_broad_lines(
        self, lib, target, fwhm
    ):
        obs_c, obs_e, true_s, sw = _simulate_observation(
            lib, target, _sens_smooth, obs_fwhm_a=fwhm
        )
        sfunc, _, _ = _run_fluxcal(
            obs_wave=OBS_WAVE,
            obs_count=obs_c,
            count_err=obs_e,
            lib=lib,
            target=target,
        )
        rel_err = np.abs(10.0 ** sfunc(OBS_WAVE) - true_s) / true_s
        inside = (OBS_WAVE >= max(OBS_WAVE[0], sw[0]) + 50.0) & (
            OBS_WAVE <= min(OBS_WAVE[-1], sw[-1]) - 50.0
        )
        assert np.median(rel_err[inside]) < 0.005
        assert np.percentile(rel_err[inside], 95) < 0.025
        assert np.max(rel_err) < 0.045

    def test_rapid_edges_of_broad_sensitivity_features(self):
        # Broad flat-top sensitivity curve with rapid 50-60 A edges
        obs_c, obs_e, true_s, _ = _simulate_observation(
            "esowdstan", "gd71", _sens_broad_box
        )
        sfunc, _, _ = _run_fluxcal(OBS_WAVE, obs_c, obs_e, "esowdstan", "gd71")
        rel_err = np.abs(10.0 ** sfunc(OBS_WAVE) - true_s) / true_s
        assert np.median(rel_err) < 0.005
        assert np.percentile(rel_err, 95) < 0.015
        assert np.max(rel_err) < 0.03

        # Steep 40 A and ultra-steep 20 A dichroic step
        for width, step in ((40.0, 0.45), (20.0, 0.60)):

            def _tfn(w, ww=width, ss=step):
                return _sens_steep_dichroic(w, width=ww, step=ss)

            obs_c2, obs_e2, true_s2, _ = _simulate_observation(
                "esowdstan", "gd71", _tfn
            )
            sfunc2, _, _ = _run_fluxcal(
                OBS_WAVE, obs_c2, obs_e2, "esowdstan", "gd71"
            )
            rel_err2 = np.abs(10.0 ** sfunc2(OBS_WAVE) - true_s2) / true_s2
            assert np.median(rel_err2) < 0.005
            assert np.percentile(rel_err2, 95) < 0.025
            assert np.max(rel_err2) < 0.045

    def test_synthetic_narrow_lines_and_broad_steep_edge_trough(self):
        sw = np.linspace(3400.0, 8600.0, 5201)
        trough = 1.0 - 0.55 / (
            (1.0 + np.exp(-(sw - 5700.0) / 12.0))
            * (1.0 + np.exp((sw - 5950.0) / 12.0))
        )
        lines = np.ones_like(sw)
        for lam0, depth, sigl in (
            (4102.0, 0.50, 4.0),
            (4340.0, 0.60, 5.0),
            (4861.0, 0.65, 5.0),
            (5175.0, 0.40, 3.0),
            (6563.0, 0.70, 5.0),
            (7065.0, 0.40, 3.0),
        ):
            lines *= 1.0 - depth * np.exp(-0.5 * ((sw - lam0) / sigl) ** 2)
        sf = 1e-13 * (sw / 5500.0) ** (-2.0) * trough * lines

        conv_f = gaussian_filter1d(sf, (16.0 / 2.355) / (sw[1] - sw[0]))
        obs_f = np.interp(OBS_WAVE + 2.0, sw, conv_f)
        true_s = _sens_steep_dichroic(OBS_WAVE)
        obs_c = obs_f / true_s
        obs_c *= 1.0 - 0.5 * np.exp(-0.5 * ((OBS_WAVE - 7610.0) / 25.0) ** 2)
        rng = np.random.default_rng(7)
        obs_e = np.abs(obs_c) / 80.0
        obs_cn = obs_c + rng.normal(0.0, obs_e)

        s1d = SpectrumOneD(verbose=False)
        s1d.add_wavelength(OBS_WAVE)
        s1d.add_count(obs_cn, obs_e)
        fc = FluxCalibration(verbose=False)
        fc.from_spectrum_oned(s1d)
        fc.standard_wave_true = sw
        fc.standard_fluxmag_true = sf
        fc.standard_bandpass = None

        sfunc = fc.get_sensitivity(return_function=True)
        rel_err = np.abs(10.0 ** sfunc(OBS_WAVE) - true_s) / true_s
        assert np.median(rel_err) < 0.005
        assert np.percentile(rel_err, 95) < 0.02

    def test_wavelength_shift_and_high_res_observation(self):
        # 3 A wavelength offset across broad Balmer lines
        obs_c, obs_e, true_s, _ = _simulate_observation(
            "esowdstan", "gd71", _sens_smooth, wave_shift_a=3.0
        )
        sfunc, _, _ = _run_fluxcal(OBS_WAVE, obs_c, obs_e, "esowdstan", "gd71")
        rel_err = np.abs(10.0 ** sfunc(OBS_WAVE) - true_s) / true_s
        assert np.median(rel_err) < 0.005
        assert np.percentile(rel_err, 95) < 0.025

        # High-res observation (0.5 A/pix) vs coarser template (2.75 A)
        hi_wave = np.linspace(3700.0, 8200.0, 4000)
        obs_ch, obs_eh, true_sh, _ = _simulate_observation(
            "esowdstan",
            "gd71",
            _sens_smooth,
            obs_wave=hi_wave,
            obs_fwhm_a=2.0,
        )
        sfunc_h, _, _ = _run_fluxcal(
            hi_wave, obs_ch, obs_eh, "esowdstan", "gd71"
        )
        rel_err_h = np.abs(10.0 ** sfunc_h(hi_wave) - true_sh) / true_sh
        assert np.median(rel_err_h) < 0.003
        assert np.percentile(rel_err_h, 95) < 0.01
        assert np.max(rel_err_h) < 0.025

    def test_low_snr_cosmic_rays_h2o_and_no_count_err(self):
        # Low SNR = 15
        obs_c, obs_e, true_s, _ = _simulate_observation(
            "esowdstan", "gd71", _sens_smooth, noise_snr=15.0
        )
        sfunc, _, _ = _run_fluxcal(OBS_WAVE, obs_c, obs_e, "esowdstan", "gd71")
        rel_err = np.abs(10.0 ** sfunc(OBS_WAVE) - true_s) / true_s
        assert np.median(rel_err) < 0.015
        assert np.percentile(rel_err, 95) < 0.04

        # Unmasked cosmic rays + H2O telluric bump + count_err=None
        obs_c2, _, true_s2, _ = _simulate_observation(
            "esowdstan", "gd71", _sens_smooth, add_h2o=True, add_cr=True
        )
        sfunc2, _, _ = _run_fluxcal(
            OBS_WAVE, obs_c2, None, "esowdstan", "gd71"
        )
        rel_err2 = np.abs(10.0 ** sfunc2(OBS_WAVE) - true_s2) / true_s2
        assert np.median(rel_err2) < 0.005
        assert np.percentile(rel_err2, 95) < 0.04
        # Cosmic ray pixels 300 and 550 must not pull the sensitivity curve
        assert rel_err2[300] < 0.02
        assert rel_err2[550] < 0.02


class TestSparseBandpassesAndRealSPRAT:
    def test_sparse_bandpass_rescues_edge_knots_and_avoids_extrap_blowup(self):
        for lib in ("ingsto", "irafiidscal"):
            obs_c, obs_e, true_s, _ = _simulate_observation(
                lib, "hiltner102", _sens_smooth
            )
            sfunc, _, s1d = _run_fluxcal(
                OBS_WAVE, obs_c, obs_e, lib, "hiltner102"
            )
            # Bandpass integration rescues 8090 A (previously dropped by
            # midpoint-to-midpoint spectres)
            assert np.any(np.isclose(s1d.wave_literature, 8090.0))
            rel_err = np.abs(10.0 ** sfunc(OBS_WAVE) - true_s) / true_s
            assert np.median(rel_err) < 0.01
            assert np.max(rel_err) < 0.08

    def test_sparse_pchip_rejects_isolated_corrupted_knot(self):
        x = np.linspace(4000.0, 8000.0, 15)
        y_true = -15.0 + 0.2 * ((x - 6000.0) / 2000.0) ** 2
        y_bad = y_true.copy()
        y_bad[7] += 0.45  # isolated +2.8x corrupted knot

        fn = _fit_pchip_sensitivity(x, y_bad, k=3, robust=True)
        assert abs(fn(x[7]) - y_true[7]) < 0.02
        # Extrapolation outside bounds is smooth and finite
        assert np.isfinite(fn(3500.0)) and np.isfinite(fn(8500.0))

    def test_real_sprat_hiltner102_calibrated_flux_and_bounded_edges(self):
        w = np.loadtxt(
            os.path.join(
                HERE, "test_data", "test_full_run_standard_wavelength.csv"
            ),
            skiprows=1,
        )
        c = np.loadtxt(
            os.path.join(
                HERE, "test_data", "test_full_run_standard_count.csv"
            ),
            delimiter=",",
            skiprows=1,
        )[:, 0]
        sfunc, fc, s1d = _run_fluxcal(w, c, None, "ingsto", "hiltner102")
        assert np.any(np.isclose(s1d.wave_literature, 8090.0))

        sens = 10.0 ** sfunc(w)
        assert np.all(np.isfinite(sens)) and np.all(sens > 0.0)
        # Edge sensitivity must not cubically explode (previously 14x-250x)
        idx_last_knot = np.argmin(np.abs(w - 8090.0))
        assert sens[-1] < 3.0 * sens[idx_last_knot]

        # Calibrated flux matches literature across 4036-8090 A
        cal_flux = sens * c
        for tw in (
            4036.0,
            4255.0,
            4566.0,
            5000.0,
            5556.0,
            6056.0,
            6790.0,
            7550.0,
            7780.0,
        ):
            i = int(np.argmin(np.abs(w - tw)))
            j = int(np.argmin(np.abs(fc.standard_wave_true - tw)))
            rel = abs(cal_flux[i] - fc.standard_fluxmag_true[j]) / (
                fc.standard_fluxmag_true[j]
            )
            assert rel < 0.06


class TestMethodsScaleInvarianceAndEdgeCases:
    def test_methods_options_and_invalid_method(self):
        obs_c, obs_e, true_s, _ = _simulate_observation(
            "esowdstan", "gd71", _sens_smooth
        )
        # Chebyshev polynomial (even at sens_deg=11, well-conditioned)
        sf_poly, _, _ = _run_fluxcal(
            OBS_WAVE,
            obs_c,
            obs_e,
            "esowdstan",
            "gd71",
            method="polynomial",
            sens_deg=11,
        )
        rel_poly = np.abs(10.0 ** sf_poly(OBS_WAVE) - true_s) / true_s
        assert np.median(rel_poly) < 0.005
        assert np.max(rel_poly) < 0.03
        # Extrapolation outside [3700, 8200] stays bounded (linear)
        assert np.isfinite(sf_poly(3400.0)) and np.isfinite(sf_poly(8600.0))

        # PCHIP method (smooth=True and smooth=False)
        sf_pchip, _, _ = _run_fluxcal(
            OBS_WAVE, obs_c, obs_e, "esowdstan", "gd71", method="pchip"
        )
        assert (
            np.median(np.abs(10.0 ** sf_pchip(OBS_WAVE) - true_s) / true_s)
            < 0.015
        )

        # Linear spline (k=1) with smooth=False, match_lsf=False, smoothing=2.0
        sf_k1, _, _ = _run_fluxcal(
            OBS_WAVE,
            obs_c,
            obs_e,
            "esowdstan",
            "gd71",
            k=1,
            smooth=False,
        )
        assert np.all(np.isfinite(sf_k1(OBS_WAVE)))

        sf_sm2, _, _ = _run_fluxcal(
            OBS_WAVE,
            obs_c,
            obs_e,
            "esowdstan",
            "gd71",
            match_lsf=False,
            smoothing=2.0,
        )
        assert (
            np.median(np.abs(10.0 ** sf_sm2(OBS_WAVE) - true_s) / true_s)
            < 0.01
        )

        # Invalid method raises NotImplementedError
        with pytest.raises(NotImplementedError):
            _run_fluxcal(
                OBS_WAVE,
                obs_c,
                obs_e,
                "esowdstan",
                "gd71",
                method="nonexistent",
            )

    @pytest.mark.parametrize("method", ["interpolate", "pchip", "polynomial"])
    @pytest.mark.parametrize("smooth", [True, False])
    def test_exact_multiplicative_scale_invariance(self, method, smooth):
        obs_c, obs_e, _, _ = _simulate_observation(
            "esowdstan", "gd71", _sens_smooth
        )
        factor = 2.75
        sf1, _, _ = _run_fluxcal(
            OBS_WAVE,
            obs_c,
            obs_e,
            "esowdstan",
            "gd71",
            method=method,
            smooth=smooth,
        )
        sf2, _, _ = _run_fluxcal(
            OBS_WAVE,
            obs_c * factor,
            obs_e * factor,
            "esowdstan",
            "gd71",
            method=method,
            smooth=smooth,
        )
        np.testing.assert_allclose(
            10.0 ** sf2(OBS_WAVE),
            (10.0 ** sf1(OBS_WAVE)) / factor,
            rtol=1e-7,
        )

    def test_edge_cases_and_helper_guards(self):
        # Helper guards
        assert _compute_bin_edges(np.array([])).size == 1
        np.testing.assert_allclose(
            _compute_bin_edges(np.array([5000.0])), [4999.5, 5000.5]
        )
        w_d, v_d, e_d, ex_d = _deduplicate_sorted(
            np.array([4000.0, 4000.0, 5000.0]),
            np.array([10.0, 20.0, 30.0]),
            errors=np.array([2.0, 2.0, 3.0]),
            extra=np.array([50.0, 50.0, 50.0]),
        )
        np.testing.assert_allclose(w_d, [4000.0, 5000.0])
        np.testing.assert_allclose(v_d, [15.0, 30.0])
        np.testing.assert_allclose(e_d, [np.sqrt(2.0), 3.0])
        np.testing.assert_allclose(ex_d, [50.0, 50.0])
        assert _normalize_mask_ranges(None) == []
        assert _normalize_mask_ranges([]) == []
        assert _normalize_mask_ranges([7000.0, 6800.0]) == [(6800.0, 7000.0)]
        assert _normalize_mask_ranges([6800.0]) == []

        # Descending wavelength + reversed/partial mask_range + unmutated input
        obs_c, obs_e, true_s, _ = _simulate_observation(
            "esowdstan", "gd71", _sens_smooth
        )
        w_desc = OBS_WAVE[::-1].copy()
        c_desc = obs_c[::-1].copy()
        e_desc = obs_e[::-1].copy()
        sfunc_desc, _, _ = _run_fluxcal(
            w_desc,
            c_desc,
            e_desc,
            "esowdstan",
            "gd71",
            mask_range=[[6960.0, 6850.0], [7580.0, 8500.0]],
        )
        np.testing.assert_array_equal(w_desc, OBS_WAVE[::-1])
        np.testing.assert_array_equal(c_desc, obs_c[::-1])
        # Scalar and 2-D array evaluation preserve shape
        val_scalar = sfunc_desc(5500.0)
        assert isinstance(val_scalar, float) and np.isfinite(val_scalar)
        grid2d = np.array([[4500.0, 5500.0], [6500.0, 7500.0]])
        out2d = sfunc_desc(grid2d)
        assert out2d.shape == (2, 2) and np.all(np.isfinite(out2d))

        # All-masked fallback warns and still returns finite sensitivity
        sfunc_allm, _, _ = _run_fluxcal(
            OBS_WAVE,
            obs_c,
            obs_e,
            "esowdstan",
            "gd71",
            mask_range=[[3000.0, 9000.0]],
        )
        assert np.all(np.isfinite(sfunc_allm(OBS_WAVE)))

        # Tiny overlaps: 0, 1, 2, 3 valid points
        for n_pts in (0, 1, 2, 3):
            s1d = SpectrumOneD(verbose=False)
            w_t = np.linspace(5000.0, 5100.0, 10)
            c_t = np.full(10, 100.0) if n_pts > 0 else np.zeros(10)
            s1d.add_wavelength(w_t)
            s1d.add_count(c_t)
            fc = FluxCalibration(verbose=False)
            fc.from_spectrum_oned(s1d)
            if n_pts == 0:
                fc.standard_wave_true = np.array([5000.0, 5050.0, 5100.0])
                fc.standard_fluxmag_true = np.array([1e-14, 1e-14, 1e-14])
            elif n_pts == 1:
                fc.standard_wave_true = np.array([5050.0])
                fc.standard_fluxmag_true = np.array([1e-14])
            elif n_pts == 2:
                fc.standard_wave_true = np.array([5020.0, 5080.0])
                fc.standard_fluxmag_true = np.array([1e-14, 1.2e-14])
            else:
                fc.standard_wave_true = np.array([5010.0, 5050.0, 5090.0])
                fc.standard_fluxmag_true = np.array([1e-14, 1.1e-14, 1.3e-14])
            sf_t = fc.get_sensitivity(mask_range=None, return_function=True)
            out_t = sf_t(np.array([4900.0, 5050.0, 5200.0]))
            assert out_t.shape == (3,)
            if n_pts == 0:
                assert np.all(np.isnan(out_t))
                assert np.isnan(sf_t(5050.0))
            else:
                assert np.all(np.isfinite(out_t))
                assert np.isfinite(sf_t(5050.0))
