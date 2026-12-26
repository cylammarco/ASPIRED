# -*- coding: utf-8 -*-
import warnings

import numpy as np
import pytest
from aspired import _extraction, extraction, spectral_reduction
from aspired.extraction import (
    optimal_extraction_horne86,
    optimal_extraction_marsh89,
    tophat_extraction,
)


def _make_gaussian_profile(n, center, sigma=1.2):
    x = np.arange(n, dtype=np.float64)
    p = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return p / p.sum()


def test_c_extension_required_without_fallback():
    assert extraction._extraction is _extraction
    assert not hasattr(extraction, "HAS_C_EXTENSION")
    assert hasattr(_extraction, "tophat_extraction")
    assert hasattr(_extraction, "optimal_extraction_horne86")
    assert hasattr(_extraction, "optimal_extraction_marsh89")


class TestTophatExtraction:
    def test_source_bad_mask_without_sky_bad_mask(self):
        src = np.array([10.0, 20.0, 9999.0, 20.0, 10.0])
        sky = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
        src_mask = np.array([False, False, True, False, False])

        sig, noise, is_opt = tophat_extraction(
            source_slice=src,
            sky_source_slice=sky,
            var_sky=1.0,
            pix_frac=0.25,
            gain=1.0,
            sky_width_dn=3,
            sky_width_up=3,
            width_dn=2,
            width_up=2,
            source_bad_mask=src_mask,
            sky_source_bad_mask=None,
        )
        expected_src = 0.75 * 10.0 + 20.0 + 20.0 + 0.25 * 10.0
        expected_sky = 0.75 * 5.0 + 15.0 + 0.25 * 5.0
        assert np.isclose(sig, expected_src - expected_sky)
        assert np.isfinite(noise) and noise >= 0.0
        assert is_opt is False

    def test_sky_bad_mask_without_source_bad_mask(self):
        src = np.array([10.0, 20.0, 30.0, 20.0, 10.0])
        sky = np.array([5.0, 5.0, 5000.0, 5.0, 5.0])
        sky_mask = [0, 0, 1, 0, 0]

        sig, noise, is_opt = tophat_extraction(
            source_slice=src,
            sky_source_slice=sky,
            var_sky=1.0,
            pix_frac=0.4,
            gain=1.0,
            sky_width_dn=3,
            sky_width_up=3,
            width_dn=2,
            width_up=2,
            source_bad_mask=None,
            sky_source_bad_mask=sky_mask,
        )
        expected_src = 0.6 * 10.0 + 20.0 + 30.0 + 20.0 + 0.4 * 10.0
        expected_sky = 0.6 * 5.0 + 5.0 + 5.0 + 0.4 * 5.0
        assert np.isclose(sig, expected_src - expected_sky)
        assert is_opt is False

    def test_boundary_mask_preserves_interior_weights(self):
        src = np.array([999.0, 100.0, 200.0, 100.0, 10.0])
        sky = np.zeros(5)
        src_mask = np.array([True, False, False, False, False])

        sig, _, _ = tophat_extraction(
            source_slice=src,
            sky_source_slice=sky,
            var_sky=0.0,
            pix_frac=0.5,
            gain=1.0,
            sky_width_dn=2,
            sky_width_up=2,
            width_dn=2,
            width_up=2,
            source_bad_mask=src_mask,
        )
        # Pixel 1 is interior (weight 1.0), pixel 4 is upper edge (weight 0.5)
        assert np.isclose(sig, 100.0 + 200.0 + 100.0 + 0.5 * 10.0)

    def test_boundary_nan_does_not_poison_sum(self):
        src = np.array([np.nan, 20.0, 50.0, 20.0, np.nan])
        sky = np.array([np.nan, 5.0, 5.0, 5.0, 5.0])

        sig, noise, _ = tophat_extraction(
            source_slice=src,
            sky_source_slice=sky,
            var_sky=1.0,
            pix_frac=0.3,
            gain=1.0,
            sky_width_dn=2,
            sky_width_up=2,
            width_dn=2,
            width_up=2,
        )
        expected_src = 20.0 + 50.0 + 20.0
        expected_sky = 5.0 + 5.0 + 5.0 + 0.3 * 5.0
        assert np.isclose(sig, expected_src - expected_sky)
        assert np.isfinite(noise)

    def test_single_pixel_slice_not_zeroed(self):
        src = np.array([42.0])
        sky = np.array([2.0])
        sig, noise, _ = tophat_extraction(
            source_slice=src,
            sky_source_slice=sky,
            var_sky=0.0,
            pix_frac=0.37,
            gain=1.0,
            sky_width_dn=1,
            sky_width_up=1,
            width_dn=0,
            width_up=0,
        )
        assert np.isclose(sig, 40.0)
        assert np.isclose(noise, np.sqrt(40.0))

    def test_edge_cases_and_validation(self):
        # Empty slices + clamped nA/nB + non-positive gain + non-finite var_sky
        sig, noise, opt = tophat_extraction(
            np.array([]), np.array([]), np.nan, 0.5, 0.0, 0, 0, 0, 0
        )
        assert sig == 0.0 and noise == 0.0 and opt is False

        # All-masked / all-NaN slices -> nA/nB clamped to 1
        sig, noise, _ = tophat_extraction(
            np.array([np.nan, np.nan]),
            np.array([5.0, 5.0]),
            1.0,
            0.25,
            1.0,
            1,
            1,
            1,
            1,
            sky_source_bad_mask=np.array([True, True]),
        )
        assert sig == 0.0 and np.isclose(noise, np.sqrt(2.0))

        # Two-pixel slice (no interior pixels) and 4-pixel slice with all
        # interior pixels masked
        sig2, _, _ = tophat_extraction(
            np.array([10.0, 20.0]),
            np.array([2.0, 2.0]),
            0.0,
            0.3,
            1.0,
            1,
            1,
            1,
            1,
        )
        assert np.isclose(sig2, (0.7 * 10.0 + 0.3 * 20.0) - 2.0)

        sig4, _, _ = tophat_extraction(
            np.array([10.0, 99.0, 99.0, 20.0]),
            np.zeros(4),
            0.0,
            0.3,
            1.0,
            2,
            2,
            2,
            2,
            source_bad_mask=np.array([False, True, True, False]),
        )
        assert np.isclose(sig4, 0.7 * 10.0 + 0.3 * 20.0)

        # Single-pixel masked slice
        sig1m, _, _ = tophat_extraction(
            np.array([42.0]),
            np.array([2.0]),
            0.0,
            0.5,
            1.0,
            1,
            1,
            1,
            1,
            source_bad_mask=np.array([True]),
        )
        assert np.isclose(sig1m, -2.0)

        # Mask length mismatch raises ValueError
        with pytest.raises(ValueError):
            tophat_extraction(
                np.ones(5),
                np.ones(5),
                1.0,
                0.5,
                1.0,
                2,
                2,
                2,
                2,
                source_bad_mask=np.zeros(3, dtype=bool),
            )
        with pytest.raises(ValueError):
            tophat_extraction(
                np.ones(5),
                np.ones(5),
                1.0,
                0.5,
                1.0,
                2,
                2,
                2,
                2,
                sky_source_bad_mask=np.zeros(3, dtype=bool),
            )

    def test_dtypes_and_strided_slices(self):
        rng = np.random.default_rng(101)
        for dtype in (np.float64, np.float32, np.int32):
            src = (rng.uniform(10.0, 200.0, size=15)).astype(dtype)
            sky = (rng.uniform(2.0, 10.0, size=15)).astype(dtype)
            src_mask = rng.random(15) < 0.2
            sky_mask = rng.random(15) < 0.2

            for sm, km in (
                (None, None),
                (src_mask, None),
                (None, sky_mask),
                (src_mask, sky_mask),
            ):
                sm_s = sm[::2] if sm is not None else None
                km_s = km[::2] if km is not None else None
                res_strided = tophat_extraction(
                    src[::2], sky[::2], 4.5, 0.37, 2.1, 4, 5, 3, 4, sm_s, km_s
                )
                src_c = np.ascontiguousarray(src[::2], dtype=np.float64)
                sky_c = np.ascontiguousarray(sky[::2], dtype=np.float64)
                sm_c = (
                    np.ascontiguousarray(sm_s, dtype=bool)
                    if sm_s is not None
                    else None
                )
                km_c = (
                    np.ascontiguousarray(km_s, dtype=bool)
                    if km_s is not None
                    else None
                )
                res_contig = tophat_extraction(
                    src_c, sky_c, 4.5, 0.37, 2.1, 4, 5, 3, 4, sm_c, km_c
                )
                assert np.isclose(
                    res_strided[0], res_contig[0], rtol=1e-12, atol=1e-12
                )
                assert np.isclose(
                    res_strided[1], res_contig[1], rtol=1e-12, atol=1e-12
                )
                assert res_strided[2] is False


class TestHorne86Extraction:
    def test_rejects_single_and_multiple_cosmic_rays(self):
        rng = np.random.default_rng(123)
        P = _make_gaussian_profile(15, 7.0, sigma=1.5)
        sky = np.full(15, 10.0)
        true_flux = 2000.0
        clean = (
            true_flux * P + sky + rng.normal(0.0, np.sqrt(true_flux * P + sky))
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            sig_clean, _, opt_clean, _, _ = optimal_extraction_horne86(
                clean, sky, P, gain=1.0, readnoise=1.0, cosmicray_sigma=5.0
            )
            assert opt_clean is True

            # Single huge cosmic ray
            cr1 = clean.copy()
            cr1[5] += 50000.0
            sig_cr1, _, opt_cr1, _, _ = optimal_extraction_horne86(
                cr1, sky, P, gain=1.0, readnoise=1.0, cosmicray_sigma=5.0
            )
            assert opt_cr1 is True
            assert np.isclose(sig_cr1, sig_clean, rtol=0.05)

            # Two cosmic rays in the same column (tests persistent mask_cr)
            cr2 = clean.copy()
            cr2[4] += 40000.0
            cr2[9] += 30000.0
            sig_cr2, _, opt_cr2, _, _ = optimal_extraction_horne86(
                cr2, sky, P, gain=1.0, readnoise=1.0, cosmicray_sigma=5.0
            )
            assert opt_cr2 is True
            assert np.isclose(sig_cr2, sig_clean, rtol=0.08)

    def test_nan_pixel_does_not_bias_flux(self):
        P = _make_gaussian_profile(11, 5.0, sigma=1.2)
        sky = np.full(11, 5.0)
        true_flux = 1000.0
        src = true_flux * P + sky
        src[5] = np.nan  # peak pixel is NaN!

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            sig, noise, is_opt, _, _ = optimal_extraction_horne86(
                src, sky, P, gain=1.0, readnoise=1.0
            )
        assert is_opt is True
        assert np.isclose(sig, true_flux, rtol=1e-6)
        assert np.isfinite(noise) and noise > 0.0

    def test_list_bad_mask_and_default_profile_and_edge_cases(self):
        src = np.array([10.0, 20.0, 30.0, 20.0, 10.0])
        sky = np.zeros(5)
        bad_list = [True, False, False, False, False]

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            sig, noise, is_opt, P, var_f = optimal_extraction_horne86(
                src, sky, profile=None, bad_mask=bad_list, readnoise=1.0
            )
        assert is_opt is True
        assert P.shape == (5,)
        assert var_f.shape == (5,)
        assert np.isfinite(sig) and np.isfinite(noise)

        # tol >= 1 and max_iter <= 0 should not raise UnboundLocalError
        s1, n1, _, _, vf1 = optimal_extraction_horne86(
            src, sky, P, tol=2.0, readnoise=1.0
        )
        assert np.isfinite(s1) and np.isfinite(n1) and vf1.shape == (5,)

        s2, n2, opt2, _, vf2 = optimal_extraction_horne86(
            src, sky, P, max_iter=0, readnoise=1.0
        )
        assert opt2 is False and np.isfinite(s2) and vf2.shape == (5,)

        # All-zero slice with readnoise=0 should not warn or return NaN
        zeros = np.zeros(5)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            sz, nz, optz, _, _ = optimal_extraction_horne86(
                zeros, zeros, P, readnoise=0.0
            )
        assert sz == 0.0 and nz == 0.0 and optz is True

        # Zero variance on nonzero f with readnoise=0 -> suboptimal cleanly
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            s_zv, n_zv, opt_zv, _, _ = optimal_extraction_horne86(
                np.array([10.0, -10.0, 0.0]),
                np.zeros(3),
                np.array([0.2, 0.5, 0.3]),
                readnoise=0.0,
            )
        assert s_zv == 0.0 and n_zv == 0.0 and opt_zv is False

        # All-masked slice returns suboptimal cleanly
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            sm, nm, optm, _, _ = optimal_extraction_horne86(
                src, sky, P, bad_mask=[True] * 5, readnoise=1.0
            )
        assert sm == 0.0 and nm == 0.0 and optm is False

        # Empty slice with profile=None
        se, ne, opte, pe, ve = optimal_extraction_horne86(
            np.array([]), np.array([]), profile=None
        )
        assert se == 0.0 and ne == 0.0 and opte is False
        assert pe.size == 0 and ve.size == 0

        # Zero profile -> denom == 0 -> suboptimal
        sd, nd, optd, _, _ = optimal_extraction_horne86(
            src, sky, np.zeros(5), readnoise=1.0
        )
        assert sd == 0.0 and nd == 0.0 and optd is False

        # f0 == 0 with asymmetric profile -> f_diff == inf -> still converges
        sf0, _, optf0, _, _ = optimal_extraction_horne86(
            np.array([10.0, -10.0, 0.0]),
            np.zeros(3),
            np.array([0.7, 0.2, 0.1]),
            readnoise=1.0,
        )
        assert optf0 is True and np.isfinite(sf0)

        # v0 == 0 (readnoise=0, src=0, nonzero sky) -> v_diff == inf ->
        # converges
        sv0, _, optv0, _, _ = optimal_extraction_horne86(
            np.zeros(3),
            np.full(3, -10.0),
            np.array([0.2, 0.6, 0.2]),
            readnoise=0.0,
        )
        assert optv0 is True and np.isfinite(sv0)

        # max_iter=1 before convergence -> is_optimal=False
        _, _, opt_mi1, _, _ = optimal_extraction_horne86(
            np.array([10.0, 50.0, 200.0, 50.0, 10.0]),
            sky,
            _make_gaussian_profile(5, 2.0, sigma=0.8),
            tol=1e-12,
            max_iter=1,
            readnoise=1.0,
        )
        assert opt_mi1 is False

        # max_iter=2 already within large tol -> is_optimal=True
        _, _, opt_mi2, _, _ = optimal_extraction_horne86(
            src, sky, P, tol=10.0, max_iter=2, readnoise=1.0
        )
        assert opt_mi2 is True

    def test_validation_errors(self):
        with pytest.raises(ValueError):
            optimal_extraction_horne86(np.ones(5), np.ones(4), np.ones(5))
        with pytest.raises(ValueError):
            optimal_extraction_horne86(np.ones(5), np.ones(5), np.ones(4))
        with pytest.raises(ValueError):
            optimal_extraction_horne86(
                np.ones(5), np.ones(5), np.ones(5), forced=True, variances=None
            )
        with pytest.raises(ValueError):
            optimal_extraction_horne86(
                np.ones(5),
                np.ones(5),
                np.ones(5),
                forced=True,
                variances=np.ones(4),
            )
        with pytest.raises(ValueError):
            optimal_extraction_horne86(
                np.ones(5), np.ones(5), np.ones(5), gain=-1.0
            )
        with pytest.raises(ValueError):
            optimal_extraction_horne86(
                np.ones(5),
                np.ones(5),
                np.ones(5),
                bad_mask=np.zeros(4, dtype=bool),
            )

    def test_large_slice_and_forced_extraction(self):
        rng = np.random.default_rng(202)
        for n in (11, 300):  # tests stack buffer (<=256) and heap path (>256)
            P = _make_gaussian_profile(n, n / 2.0, sigma=max(1.5, n / 20.0))
            sky = np.full(n, 8.0)
            src = (
                3000.0 * P
                + sky
                + rng.normal(0.0, np.sqrt(3000.0 * P + sky + 4.0))
            )
            src[n // 2 - 1] += 50000.0
            src[n // 2 + 2] += 30000.0
            bad = np.zeros(n, dtype=bool)
            bad[0] = True
            src[1] = np.nan

            sig, noise, is_opt, prof_out, var_out = optimal_extraction_horne86(
                src,
                sky,
                P,
                tol=1e-6,
                max_iter=50,
                gain=1.5,
                readnoise=2.0,
                cosmicray_sigma=5.0,
                bad_mask=bad,
            )
            assert is_opt is True
            assert np.isclose(sig, 3000.0, rtol=0.10)
            assert np.isfinite(noise) and noise > 0.0
            assert prof_out.shape == (n,) and np.all(np.isfinite(prof_out))
            assert var_out.shape == (n,) and np.all(np.isfinite(var_out))

            # Forced extraction matches exact inverse-variance weighted formula
            var_in = np.full(n, 25.0)
            f_sig, f_noise, f_opt, _, _ = optimal_extraction_horne86(
                src, sky, P, forced=True, variances=var_in, bad_mask=bad
            )
            valid = (~bad) & np.isfinite(src) & np.isfinite(sky)
            inv_v = 1.0 / var_in[valid]
            denom = np.sum((P[valid] ** 2) * inv_v)
            exp_sig = np.sum(P[valid] * (src[valid] - sky[valid]) * inv_v)
            exp_sig /= denom
            exp_noise = np.sqrt(np.sum(P[valid]) / denom)
            assert f_opt is True
            assert np.isclose(f_sig, exp_sig, rtol=1e-12, atol=1e-12)
            assert np.isclose(f_noise, exp_noise, rtol=1e-12, atol=1e-12)


class TestMarsh89Extraction:
    def _make_synthetic_frame(
        self,
        n_spatial=45,
        n_spec=80,
        trace_center=22.0,
        tilt=0.03,
        flux=2000.0,
        sky_level=10.0,
        sigma=1.5,
        seed=7,
    ):
        rng = np.random.default_rng(seed)
        x = np.arange(n_spatial, dtype=np.float64)[:, None]
        j = np.arange(n_spec, dtype=np.float64)
        trace = trace_center + tilt * (j - n_spec / 2.0)
        prof = np.exp(-0.5 * ((x - trace[None, :]) / sigma) ** 2)
        prof /= prof.sum(axis=0, keepdims=True)
        signal = flux * prof
        residual = np.full((n_spatial, n_spec), sky_level, dtype=np.float64)
        clean = signal + residual
        frame = clean + rng.normal(0.0, np.sqrt(clean + 1.0))
        variance = np.abs(frame) + 1.0
        return frame, residual, variance, trace, flux

    def test_apwidth_tuple_respected_and_no_input_mutation(self):
        frame, residual, variance, trace, flux = self._make_synthetic_frame()
        var_orig = variance.copy()
        res_orig = residual.copy()
        res_with_nan = residual.copy()
        res_with_nan[0, 0] = np.nan

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            spec_narrow, _, opt_n, _, _ = optimal_extraction_marsh89(
                frame=frame,
                residual_frame=res_with_nan,
                variance=variance,
                trace=trace,
                spectrum=None,
                readnoise=1.0,
                apwidth=(1, 1),
                npoly=15,
                pord=2,
                qmode="fast-linear",
            )
            spec_wide, _, opt_w, _, _ = optimal_extraction_marsh89(
                frame=frame,
                residual_frame=residual,
                variance=variance,
                trace=trace,
                spectrum=None,
                readnoise=1.0,
                apwidth=(6, 6),
                npoly=15,
                pord=2,
                qmode="fast-linear",
            )

        # Caller arrays must not be mutated
        np.testing.assert_array_equal(variance, var_orig)
        assert np.isnan(res_with_nan[0, 0])
        np.testing.assert_array_equal(residual, res_orig)
        assert opt_n.dtype == bool and opt_w.dtype == bool
        assert opt_n.all() and opt_w.all()
        assert np.isclose(np.median(spec_wide), flux, rtol=0.03)
        # With narrow tuple (1, 1) vs wide (6, 6), outputs differ because
        # tuple apwidth is actually honored instead of defaulting to (7, 7)
        assert not np.allclose(spec_narrow, spec_wide)

    def test_cosmic_ray_rejected_and_nan_does_not_disable_cr_rejection(self):
        frame, residual, variance, trace, flux = self._make_synthetic_frame(
            n_spatial=41, n_spec=60, trace_center=20.0, tilt=0.0
        )
        # Inject strong cosmic rays in 2 columns (with nreject=1 to exercise
        # nreject cutoff sorting) plus a NaN pixel elsewhere
        frame_cr = frame.copy()
        frame_cr[20, 30] += 80000.0
        frame_cr[21, 15] += 50000.0
        frame_cr[2, 5] = np.nan
        var_cr = np.abs(np.nan_to_num(frame_cr, nan=10.0)) + 1.0

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            spec, err, is_opt, prof, var0 = optimal_extraction_marsh89(
                frame=frame_cr,
                residual_frame=residual,
                variance=var_cr,
                trace=trace,
                spectrum=None,
                readnoise=1.0,
                apwidth=(5, 5),
                npoly=15,
                pord=2,
                cosmicray_sigma=5.0,
                qmode="fast-linear",
                nreject=1,
            )

        assert is_opt.all()
        assert np.isclose(spec[30], flux, rtol=0.05)
        assert np.isclose(spec[15], flux, rtol=0.05)
        assert np.isfinite(err).all()

    def test_qmodes_agree_and_polyspacing_coverage(self):
        frame, residual, variance, trace, flux = self._make_synthetic_frame(
            n_spatial=35, n_spec=30, trace_center=17.0, tilt=0.05
        )
        for spacing in (0.6, 1.0, 2.0):
            res_fl = optimal_extraction_marsh89(
                frame,
                residual,
                variance,
                trace,
                readnoise=1.0,
                apwidth=5,
                npoly=11,
                polyspacing=spacing,
                pord=2,
                qmode="fast-linear",
            )
            res_sl = optimal_extraction_marsh89(
                frame,
                residual,
                variance,
                trace,
                readnoise=1.0,
                apwidth=5,
                npoly=11,
                polyspacing=spacing,
                pord=2,
                qmode="slow-linear",
            )
            np.testing.assert_allclose(
                res_fl[0], res_sl[0], rtol=1e-10, atol=1e-10
            )
            np.testing.assert_allclose(
                res_fl[3], res_sl[3], rtol=1e-10, atol=1e-10
            )

            res_fn = optimal_extraction_marsh89(
                frame,
                residual,
                variance,
                trace,
                readnoise=1.0,
                apwidth=5,
                npoly=11,
                polyspacing=spacing,
                pord=2,
                qmode="fast-nearest",
            )
            res_sn = optimal_extraction_marsh89(
                frame,
                residual,
                variance,
                trace,
                readnoise=1.0,
                apwidth=5,
                npoly=11,
                polyspacing=spacing,
                pord=2,
                qmode="slow-nearest",
            )
            np.testing.assert_allclose(
                res_fn[0], res_sn[0], rtol=1e-10, atol=1e-10
            )
            np.testing.assert_allclose(
                res_fn[3], res_sn[3], rtol=1e-10, atol=1e-10
            )

    def test_small_frame_edge_trace_and_symmetric_profile(self):
        # Trace near edge (row 2) with apwidth=7 must not wrap around or crash
        frame, residual, variance, trace, _ = self._make_synthetic_frame(
            n_spatial=15, n_spec=12, trace_center=2.0, tilt=0.0, sigma=1.0
        )
        spec, err, is_opt, prof, var0 = optimal_extraction_marsh89(
            frame,
            residual,
            variance,
            trace,
            readnoise=1.0,
            apwidth=(7, 7),
            npoly=9,
            pord=1,
            qmode="fast-linear",
            nreject=500,  # larger than frame size!
        )
        assert spec.shape == (12,)
        assert np.isfinite(spec).all()
        assert is_opt.dtype == bool

        # Symmetric noiseless Gaussian should yield symmetric profile
        n_sp, n_x = 31, 40
        y = np.arange(n_sp, dtype=np.float64)[:, None]
        p_true = np.exp(-0.5 * ((y - 15.0) / 1.5) ** 2)
        p_true /= p_true.sum()
        sym_frame = np.broadcast_to(1000.0 * p_true + 5.0, (n_sp, n_x)).copy()
        sym_res = np.full((n_sp, n_x), 5.0)
        sym_var = sym_frame + 1.0
        sym_trace = np.full(n_x, 15.0)
        _, _, _, sym_prof, _ = optimal_extraction_marsh89(
            sym_frame,
            sym_res,
            sym_var,
            sym_trace,
            readnoise=1.0,
            apwidth=6,
            npoly=11,
            pord=2,
            qmode="fast-linear",
        )
        mid = sym_prof[20]
        np.testing.assert_allclose(mid, mid[::-1], atol=1e-10)

    def test_edge_cases_and_validation(self):
        frame, residual, variance, trace, flux = self._make_synthetic_frame(
            n_spatial=25, n_spec=20, trace_center=12.0, tilt=0.0
        )

        # Validation errors
        with pytest.raises(ValueError):
            optimal_extraction_marsh89(
                frame, residual, variance, trace, polyspacing=0.0
            )
        with pytest.raises(ValueError):
            optimal_extraction_marsh89(
                frame, residual, variance, trace, npoly=0
            )
        with pytest.raises(ValueError):
            optimal_extraction_marsh89(
                frame, residual, variance, trace, pord=-1
            )

        # Explicit spectrum (with NaN) + invalid apwidth fallback to (7, 7)
        spec_in = np.full(20, flux)
        spec_in[0] = np.nan
        s_exp, _, opt_exp, _, _ = optimal_extraction_marsh89(
            frame,
            residual,
            variance,
            trace,
            spectrum=spec_in,
            readnoise=1.0,
            apwidth="invalid",
            npoly=9,
            pord=1,
            qmode="fast-linear",
        )
        assert opt_exp.all()
        assert np.isfinite(s_exp).all()

        # Trace completely outside frame -> empty q_mask early return
        s_out, e_out, opt_out, _, _ = optimal_extraction_marsh89(
            frame,
            residual,
            variance,
            np.full(20, 500.0),
            readnoise=1.0,
            npoly=5,
            pord=1,
            qmode="fast-nearest",
        )
        assert not opt_out.any()
        assert np.all(s_out == 0.0) and np.all(e_out == 9e9)

        # Mixed edge columns: NaN trace, out-of-frame trace (lo >= hi),
        # all-masked column (not any(valid)), and 3x3 bad-pixel patch (rad > 1)
        tr_edge = trace.copy()
        tr_edge[0] = np.nan
        tr_edge[1] = -50.0
        good = np.ones_like(frame, dtype=bool)
        good[:, 2] = False
        good[11:14, 9:12] = False  # 3x3 patch forces rad > 1 interpolation
        s_e, _, opt_e, _, _ = optimal_extraction_marsh89(
            frame,
            residual,
            variance,
            tr_edge,
            readnoise=1.0,
            apwidth=4,
            goodpixelmask=good,
            npoly=9,
            pord=1,
            qmode="fast-linear",
        )
        assert opt_e[0] is np.bool_(False)
        assert opt_e[1] is np.bool_(False)
        assert opt_e[2] is np.bool_(False)
        assert opt_e[10] is np.bool_(True)

        # Zero-signal frame -> zero C matrix / denom == 0 -> suboptimal cleanly
        z_frame = np.zeros((15, 10))
        z_var = np.ones((15, 10))
        z_trace = np.full(10, 7.0)
        s_z, e_z, opt_z, _, _ = optimal_extraction_marsh89(
            z_frame,
            z_frame,
            z_var,
            z_trace,
            readnoise=1.0,
            apwidth=3,
            npoly=5,
            pord=1,
            qmode="fast-linear",
        )
        assert not opt_z.any()
        assert np.all(s_z == 0.0) and np.all(e_z == 9e9)

        # All-bad goodpixelmask with spectrum=None -> n_good == 0 -> suboptimal
        s_ab, e_ab, opt_ab, _, _ = optimal_extraction_marsh89(
            frame,
            residual,
            variance,
            trace,
            readnoise=1.0,
            apwidth=3,
            goodpixelmask=np.zeros_like(frame, dtype=bool),
            npoly=5,
            pord=1,
            qmode="slow-linear",
        )
        assert not opt_ab.any()
        assert np.all(s_ab == 0.0) and np.all(e_ab == 9e9)

        # NaN trace across slow-linear and slow-nearest too
        tr_nan_only = trace.copy()
        tr_nan_only[0] = np.nan
        for qm in ("slow-linear", "slow-nearest"):
            _, _, opt_qm, _, _ = optimal_extraction_marsh89(
                frame,
                residual,
                variance,
                tr_nan_only,
                readnoise=1.0,
                apwidth=3,
                npoly=5,
                pord=1,
                qmode=qm,
            )
            assert opt_qm[0] is np.bool_(False)
            assert opt_qm[10] is np.bool_(True)

    def test_all_qmodes_with_cr_nan_and_rank_deficient_jacobi(self):
        rng = np.random.default_rng(303)
        n_sp, n_x = 35, 45
        y = np.arange(n_sp, dtype=np.float64)[:, None]
        j = np.arange(n_x, dtype=np.float64)
        trace = 17.0 + 0.04 * (j - n_x / 2.0)
        prof = np.exp(-0.5 * ((y - trace[None, :]) / 1.6) ** 2)
        prof /= prof.sum(axis=0, keepdims=True)
        residual = np.full((n_sp, n_x), 12.0)
        clean = 2500.0 * prof + residual
        frame = clean + rng.normal(0.0, np.sqrt(clean + 2.0))
        # Add a bad pixel inside the aperture + a cosmic ray
        frame[17, 10] = np.nan
        frame[18, 25] += 40000.0
        variance = np.abs(np.nan_to_num(frame, nan=10.0)) + 2.0

        results = {}
        for qmode in (
            "fast-linear",
            "slow-linear",
            "fast-nearest",
            "slow-nearest",
        ):
            res = optimal_extraction_marsh89(
                frame,
                residual,
                variance,
                trace,
                None,
                1.5,
                (5, 6),
                None,
                13,
                0.75,
                3,
                5.0,
                qmode,
                2,
                20,
            )
            results[qmode] = res
            assert res[2].all()
            assert np.isclose(np.median(res[0]), 2500.0, rtol=0.03)
            assert np.isfinite(res[1]).all()
            assert np.isfinite(res[3]).all()
            assert np.isfinite(res[4]).all()

        np.testing.assert_allclose(
            results["fast-linear"][0],
            results["slow-linear"][0],
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            results["fast-nearest"][0],
            results["slow-nearest"][0],
            rtol=1e-10,
            atol=1e-10,
        )

        # Rank-deficient case: pord=6 with only 3 valid spectral columns ->
        # exercises the cyclic Jacobi symmetric pseudoinverse solver in C.
        good = np.zeros((n_sp, n_x), dtype=bool)
        good[:, [5, 22, 40]] = True
        r_rd = optimal_extraction_marsh89(
            clean,
            residual,
            np.abs(clean) + 1.0,
            trace,
            None,
            1.0,
            (5, 5),
            good,
            9,
            1.0,
            6,
            5.0,
            "fast-linear",
            10,
            5,
        )
        assert np.isfinite(r_rd[0]).all()
        assert np.isfinite(r_rd[3]).all()
        assert r_rd[2][[5, 22, 40]].all()
        np.testing.assert_allclose(
            r_rd[0][[5, 22, 40]],
            np.full(3, 2500.0),
            rtol=1e-2,
            atol=1e-2,
        )


def test_ap_trace_rescale_includes_unity_scale():
    y = np.arange(50, dtype=np.float64)[:, None]
    prof = np.exp(-0.5 * ((y - 25.0) / 1.5) ** 2)
    img = np.broadcast_to(5000.0 * prof + 5.0, (50, 200)).copy()
    twod = spectral_reduction.TwoDSpec(
        img, log_file_name=None, log_level="CRITICAL", readnoise=0.1, gain=1.0
    )
    # scaling_range includes 1.0 -> exercises both branches of 1.0 guard
    twod.ap_trace(
        rescale=True,
        scaling_min=0.999,
        scaling_max=1.001,
        scaling_step=0.001,
        fit_deg=0,
    )
    assert np.isclose(np.mean(twod.spectrum_list[0].trace), 25.0, atol=0.1)
