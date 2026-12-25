#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Functions for spectral extraction"""

import numpy as np

try:
    from . import _extraction as _c_extraction

    HAS_C_EXTENSION = True
except ImportError:  # pragma: no cover
    _c_extraction = None
    HAS_C_EXTENSION = False


def _tophat_weighted_sum(
    arr: np.ndarray,
    bad_mask: np.ndarray,
    pix_frac: float,
):
    """Compute sub-pixel aperture sum while preserving boundary weights."""
    n = arr.size
    if n == 0:
        return 0.0, 0

    invalid = ~np.isfinite(arr)
    if bad_mask is not None:
        if bad_mask.size != n:
            raise ValueError(
                f"Mask length ({bad_mask.size}) must match slice length ({n})."
            )
        invalid = invalid | bad_mask

    n_invalid = int(np.sum(invalid))
    if n_invalid == n:
        return 0.0, n_invalid

    if n == 1:
        return (0.0 if invalid[0] else float(arr[0])), n_invalid

    total = 0.0
    if not invalid[0]:
        total += (1.0 - pix_frac) * float(arr[0])
    if n > 2:
        interior_valid = ~invalid[1:-1]
        if np.any(interior_valid):
            total += float(np.sum(arr[1:-1][interior_valid]))
    if not invalid[-1]:
        total += pix_frac * float(arr[-1])

    return total, n_invalid


def _tophat_extraction_py(
    source_slice: np.ndarray,
    sky_source_slice: np.ndarray,
    var_sky: float,
    pix_frac: float,
    gain: float,
    sky_width_dn: int,
    sky_width_up: int,
    width_dn: int,
    width_up: int,
    source_bad_mask: np.ndarray = None,
    sky_source_bad_mask: np.ndarray = None,
):
    src = np.asarray(source_slice, dtype=np.float64).ravel()
    sky_src = np.asarray(sky_source_slice, dtype=np.float64).ravel()

    src_bad = (
        np.asarray(source_bad_mask, dtype=bool).ravel()
        if source_bad_mask is not None
        else None
    )
    sky_bad = (
        np.asarray(sky_source_bad_mask, dtype=bool).ravel()
        if sky_source_bad_mask is not None
        else None
    )

    source_plus_sky, n_invalid_src = _tophat_weighted_sum(
        src, src_bad, pix_frac
    )
    sky, n_invalid_sky = _tophat_weighted_sum(sky_src, sky_bad, pix_frac)

    # number of bkgd pixels
    nB = sky_width_dn + sky_width_up - n_invalid_sky
    if nB <= 0:
        nB = 1
    # number of aperture pixels
    nA = width_dn + width_up - n_invalid_src
    if nA <= 0:
        nA = 1

    # Based on aperture phot err description by F. Masci,
    # Caltech:
    # http://wise2.ipac.caltech.edu/staff/fmasci/
    #   ApPhotUncert.pdf
    _signal = source_plus_sky - sky
    # guard against invalid combinations
    term = (_signal / gain) if (np.isfinite(gain) and gain > 0.0) else 0.0
    bg_term = (nA + nA**2.0 / nB) * var_sky if np.isfinite(var_sky) else 0.0
    total_var = max(0.0, term + bg_term)
    _noise = float(np.sqrt(total_var))

    return float(_signal), _noise, False


def tophat_extraction(
    source_slice: np.ndarray,
    sky_source_slice: np.ndarray,
    var_sky: float,
    pix_frac: float,
    gain: float,
    sky_width_dn: int,
    sky_width_up: int,
    width_dn: int,
    width_up: int,
    source_bad_mask: np.ndarray = None,
    sky_source_bad_mask: np.ndarray = None,
):
    """
    Make sure the counts are the number of photoelectrons or an equivalent
    detector unit, and not counts per second.

    Parameters
    ----------
    source_slice: 1-d numpy array (N)
        The counts along the profile for aperture extraction.
    sky_source_slice: 1-d numpy array (M)
        Count of the fitted sky along the pix, has to be the same
        length
    var_sky: float
        The variance of the sky_source_slice (measured, not fitted)
    pix_frac: float
        The decimal places of the centroid.
    gain: float
        Detector gain, in electrons per ADU
    sky_width_dn: int
        Number of pixels used for sky modelling on the lower side of the
        spectrum.
    sky_width_up: int
        Number of pixels used for sky modelling on the upper side of the
        spectrum.
    width_dn: int
        Number of pixels used for aperture extraction on the lower side
        of the spectrum.
    width_up: int
        Number of pixels used for aperture extraction on the upper side
        of the spectrum.
    source_bad_mask: 1-d numpy array (N, default: None)
        Masking the unusable pixels for extraction.
    sky_source_bad_mask: 1-d numpy array (M, default: None)
        Masking the unusable pixels for sky subtraction.

    """
    if _c_extraction is not None:
        return _c_extraction.tophat_extraction(
            source_slice,
            sky_source_slice,
            var_sky,
            pix_frac,
            gain,
            sky_width_dn,
            sky_width_up,
            width_dn,
            width_up,
            source_bad_mask,
            sky_source_bad_mask,
        )
    return _tophat_extraction_py(
        source_slice=source_slice,
        sky_source_slice=sky_source_slice,
        var_sky=var_sky,
        pix_frac=pix_frac,
        gain=gain,
        sky_width_dn=sky_width_dn,
        sky_width_up=sky_width_up,
        width_dn=width_dn,
        width_up=width_up,
        source_bad_mask=source_bad_mask,
        sky_source_bad_mask=sky_source_bad_mask,
    )


def _optimal_extraction_horne86_py(
    source_slice: np.ndarray,
    sky: np.ndarray,
    profile: np.ndarray = None,
    tol: float = 1e-6,
    max_iter: int = 99,
    gain: float = 1.0,
    readnoise: float = 0.0,
    cosmicray_sigma: float = 5.0,
    forced: bool = False,
    variances: np.ndarray = None,
    bad_mask: np.ndarray = None,
):
    src = np.asarray(source_slice, dtype=np.float64).ravel()
    sky_arr = np.asarray(sky, dtype=np.float64).ravel()
    n = src.size

    if sky_arr.size != n:
        raise ValueError(
            f"sky length ({sky_arr.size}) must match source_slice length ({n})."
        )

    if profile is None:
        if n > 0:
            P = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            P = np.empty(0, dtype=np.float64)
    else:
        P = np.asarray(profile, dtype=np.float64).ravel()
        if P.size != n:
            raise ValueError(
                f"profile length ({P.size}) must match source_slice length ({n})."
            )

    if forced:
        if variances is None:
            raise ValueError("variances must be provided when forced=True.")
        var_in = np.asarray(variances, dtype=np.float64).ravel()
        if var_in.size != n:
            raise ValueError(
                f"variances length ({var_in.size}) must match source_slice "
                f"length ({n})."
            )
    else:
        if not np.isfinite(gain) or gain <= 0.0:
            raise ValueError("gain must be positive and finite.")
        var_in = None

    rn2 = float(readnoise) ** 2.0
    inv_gain = 1.0 / float(gain) if (np.isfinite(gain) and gain > 0.0) else 0.0
    max_iter_int = int(max_iter)

    # Persistent good-pixel & cosmic-ray mask (also excludes non-finite pixels)
    mask_cr = np.isfinite(src) & np.isfinite(sky_arr) & np.isfinite(P)
    if bad_mask is not None:
        bm = np.asarray(bad_mask, dtype=bool).ravel()
        if bm.size != n:
            raise ValueError(
                f"bad_mask length ({bm.size}) must match source_slice "
                f"length ({n})."
            )
        mask_cr = mask_cr & ~bm

    if forced:
        mask_cr = mask_cr & np.isfinite(var_in) & (var_in > 0.0)

    # step 2 - initial variance estimates
    var1 = rn2 + np.abs(src) * inv_gain
    var_f = var_in.copy() if forced else var1.copy()

    if n == 0 or not np.any(mask_cr):
        return 0.0, 0.0, False, P, var_f

    # step 4a - extract standard spectrum (over valid pixels only)
    f = src - sky_arr
    f1 = float(np.sum(f[mask_cr]))

    # step 4b - variance of standard spectrum (sum of pixel variances)
    v1 = float(np.sum(var_f[mask_cr]))

    if max_iter_int <= 0:
        return f1, float(np.sqrt(max(0.0, v1))), False, P, var_f

    cr_sigma2 = float(cosmicray_sigma) ** 2.0 if cosmicray_sigma > 0.0 else 0.0
    i = 0
    is_optimal = True

    while True:
        f0 = f1
        v0 = v1

        # step 6 - revise variance estimates
        if forced:
            var_f = var_in
        else:
            var_f = rn2 + np.abs(P * f0 + sky_arr) * inv_gain

        # step 7 - cosmic ray mask: start after 2nd iteration (i > 1),
        # reject at most 1 worst outlier pixel per iteration, and keep it
        # masked on subsequent iterations.
        masked_this_iter = False
        if (i > 1) and (not forced) and (cr_sigma2 > 0.0):
            valid_cr = mask_cr & np.isfinite(var_f) & (var_f > 0.0)
            if np.any(valid_cr):
                valid_idx = np.flatnonzero(valid_cr)
                chi2 = (f[valid_idx] - P[valid_idx] * f0) ** 2.0 / var_f[
                    valid_idx
                ]
                worst_pos = int(np.argmax(chi2))
                if chi2[worst_pos] > cr_sigma2:
                    mask_cr[valid_idx[worst_pos]] = False
                    masked_this_iter = True

        valid = mask_cr & np.isfinite(var_f) & (var_f > 0.0)
        if not np.any(valid):
            if (
                (not forced)
                and (rn2 == 0.0)
                and np.any(mask_cr)
                and np.all(var_f[mask_cr] == 0.0)
                and np.all(f[mask_cr] == 0.0)
            ):
                f1 = 0.0
                v1 = 0.0
                is_optimal = True
                break
            f1 = 0.0
            v1 = 0.0
            is_optimal = False
            break

        P_v = P[valid]
        f_v = f[valid]
        inv_v = 1.0 / var_f[valid]
        denom = float(np.sum((P_v * P_v) * inv_v))

        if (not np.isfinite(denom)) or (denom <= 0.0):
            f1 = 0.0
            v1 = 0.0
            is_optimal = False
            break

        # step 8a - extract optimal signal
        f1 = float(np.sum((P_v * f_v) * inv_v)) / denom

        # step 8b - variance of optimal signal
        v1 = float(np.sum(P_v)) / denom

        if f1 == f0:
            f_diff = 0.0
        elif f0 != 0.0:
            f_diff = abs((f1 - f0) / f0)
        else:
            f_diff = np.inf

        if v1 == v0:
            v_diff = 0.0
        elif v0 != 0.0:
            v_diff = abs((v1 - v0) / v0)
        else:
            v_diff = np.inf

        i += 1

        converged = (
            (f_diff <= tol)
            and (v_diff <= tol)
            and (not masked_this_iter)
            and (forced or (cr_sigma2 <= 0.0) or (i > 2))
        )
        if converged:
            break

        if i >= max_iter_int:
            if not (
                (f_diff <= tol) and (v_diff <= tol) and (not masked_this_iter)
            ):
                is_optimal = False
            break

    signal = float(f1)
    noise = float(np.sqrt(max(0.0, v1)))

    return signal, noise, is_optimal, P, var_f


def optimal_extraction_horne86(
    source_slice: np.ndarray,
    sky: np.ndarray,
    profile: np.ndarray = None,
    tol: float = 1e-6,
    max_iter: int = 99,
    gain: float = 1.0,
    readnoise: float = 0.0,
    cosmicray_sigma: float = 5.0,
    forced: bool = False,
    variances: np.ndarray = None,
    bad_mask: np.ndarray = None,
):
    """
    Make sure the counts are the number of photoelectrons or an equivalent
    detector unit, and not counts per second or ADU.

    Iterate to get the optimal signal. Following the algorithm on
    Horne, 1986, PASP, 98, 609 (1986PASP...98..609H). The 'steps' in the
    inline comments are in reference to this article.

    The LOWESS setting can be found at:
    https://www.statsmodels.org/dev/generated/
        statsmodels.nonparametric.smoothers_lowess.lowess.html

    Parameters
    ----------
    source_slice: 1D numpy.ndarray (N)
        The counts along the profile for extraction, including the sky
        regions to be fitted and subtracted from. (NOT count per second)
    sky: 1D numpy.ndarray (N)
        Count of the fitted sky along the pix, has to be the same
        length as pix
    profile: 1D numpy.ndarray (N)
        The spatial profile along the aperture.
    tol: float
        The tolerance limit for the convergence
    max_iter: int
        The maximum number of iteration in the optimal extraction
    gain: float (Default: 1.0)
        Detector gain, in electrons per ADU
    readnoise: float
        Detector readnoise, in electrons.
    cosmicray_sigma: float (Default: 5.0)
        Sigma-clipping threshold for cleaning & cosmic ray rejection.
    forced: bool
        Forced extraction with the given weights.
    variances: 1D numpy.ndarray (N)
        The 1/weights of used for optimal extraction, has to be the
        same length as the pix. Only used if forced is True.
    bad_mask: list or None (Default: None)
        Mask of the bad or unusable pixels.

    Returns
    -------
    signal: float
        The optimal signal.
    noise: float
        The noise associated with the optimal signal.
    is_optimal: bool
        Flag indicating whether the extraction at that pixel was
        optimal or not. True = optimal, False = suboptimal.
    P: numpy array
        The line spread function of the extraction
    var_f: numpy array
        The variance in the extraction.

    """
    if _c_extraction is not None:
        return _c_extraction.optimal_extraction_horne86(
            source_slice,
            sky,
            profile,
            tol,
            max_iter,
            gain,
            readnoise,
            cosmicray_sigma,
            forced,
            variances,
            bad_mask,
        )
    return _optimal_extraction_horne86_py(
        source_slice=source_slice,
        sky=sky,
        profile=profile,
        tol=tol,
        max_iter=max_iter,
        gain=gain,
        readnoise=readnoise,
        cosmicray_sigma=cosmicray_sigma,
        forced=forced,
        variances=variances,
        bad_mask=bad_mask,
    )


def _interp_nearest_good_pixel(
    sky_subframe: np.ndarray,
    goodpixelmask: np.ndarray,
    j0: int,
    i0: int,
    n_nearest: int,
) -> float:
    """Interpolate a bad pixel from its nearest good neighbors."""
    n_spec, n_spat = sky_subframe.shape
    max_rad = max(n_spec, n_spat)
    for rad in range(1, max_rad + 1):
        jmin = max(0, j0 - rad)
        jmax = min(n_spec, j0 + rad + 1)
        imin = max(0, i0 - rad)
        imax = min(n_spat, i0 + rad + 1)
        sub_good = goodpixelmask[jmin:jmax, imin:imax]
        n_found = int(np.sum(sub_good))
        if (n_found < n_nearest) and (rad < max_rad):
            continue
        if n_found == 0:
            return 0.0
        jj, ii = np.nonzero(sub_good)
        dj = (jj + jmin) - j0
        di = (ii + imin) - i0
        d2 = dj * dj + di * di
        vals = sky_subframe[jmin:jmax, imin:imax][sub_good]
        order = np.argsort(d2)
        k_take = min(n_nearest, n_found)
        cutoff = d2[order[k_take - 1]]
        keep = d2 <= cutoff
        return float(np.mean(vals[keep]))
    return 0.0


def _solve_marsh_system(C: np.ndarray, X: np.ndarray):
    """Solve Marsh89 normal equations C @ b = X without determinant overflow."""
    m = C.shape[0]
    b_soln = np.zeros(m, dtype=np.float64)
    diag = np.diag(C)
    active = np.isfinite(diag) & (diag > 0.0)
    if not np.any(active):
        return b_soln

    C_act = C[np.ix_(active, active)]
    X_act = X[active]
    try:
        cond = np.linalg.cond(C_act)
        if np.isfinite(cond) and cond < 1e12:
            b_act = np.linalg.solve(C_act, X_act)
        else:
            b_act, _, _, _ = np.linalg.lstsq(C_act, X_act, rcond=1e-12)
    except np.linalg.LinAlgError:
        b_act, _, _, _ = np.linalg.lstsq(C_act, X_act, rcond=1e-12)

    b_soln[active] = b_act
    return b_soln


def _optimal_extraction_marsh89_py(
    frame,
    residual_frame: np.ndarray,
    variance: np.ndarray,
    trace: np.ndarray,
    spectrum: np.ndarray = None,
    readnoise: float = 0.0,
    apwidth: int = 7,
    goodpixelmask: np.ndarray = None,
    npoly: int = 21,
    polyspacing: float = 1,
    pord: int = 2,
    cosmicray_sigma: float = 5.0,
    qmode: str = "slow-nearest",
    nreject: int = 100,
    max_iter: int = 99,
):
    polyspacing = float(polyspacing)
    if (not np.isfinite(polyspacing)) or (polyspacing <= 0.0):
        raise ValueError("polyspacing must be positive and finite.")
    npoly = int(npoly)
    pord = int(pord)
    if npoly < 1:
        raise ValueError("npoly must be at least 1.")
    if pord < 0:
        raise ValueError("pord must be non-negative.")

    # Do not mutate caller-owned arrays
    frame = np.array(
        np.asarray(frame, dtype=np.float64).T,
        dtype=np.float64,
        order="C",
        copy=True,
    )
    residual_frame = np.array(
        np.asarray(residual_frame, dtype=np.float64).T,
        dtype=np.float64,
        order="C",
        copy=True,
    )
    variance = np.array(
        np.asarray(variance, dtype=np.float64).T,
        dtype=np.float64,
        order="C",
        copy=True,
    )

    if isinstance(apwidth, (float, int)) and not isinstance(apwidth, bool):
        width_dn = int(apwidth)
        width_up = int(apwidth)
    elif isinstance(apwidth, (list, tuple, np.ndarray)) and len(apwidth) == 2:
        width_dn = int(apwidth[0])
        width_up = int(apwidth[1])
    else:
        width_dn = 7
        width_up = 7

    spectral_size, spatial_size = frame.shape
    trace_arr = np.asarray(trace, dtype=np.float64).ravel()

    if goodpixelmask is not None:
        goodpixelmask = np.array(
            np.asarray(goodpixelmask).T, dtype=bool, order="C", copy=True
        )
    else:
        goodpixelmask = np.ones((spectral_size, spatial_size), dtype=bool)

    goodpixelmask &= (
        np.isfinite(frame) & np.isfinite(variance) & (variance > 0.0)
    )

    # Mask any bad values in residual_frame
    residual_frame[~np.isfinite(residual_frame)] = 0.0

    sky_subframe = np.where(np.isfinite(frame), frame - residual_frame, 0.0)

    if spectrum is None:
        n_good = int(np.sum(goodpixelmask))
        n_near = min(8, n_good)
        spec_arr = np.zeros(spectral_size, dtype=np.float64)
        for j in range(spectral_size):
            if not np.isfinite(trace_arr[j]):
                continue
            lo = max(0, int(trace_arr[j]) - width_dn)
            hi = min(spatial_size, int(trace_arr[j]) + width_up + 1)
            if lo < hi:
                ssum = 0.0
                for i_pix in range(lo, hi):
                    if goodpixelmask[j, i_pix]:
                        ssum += float(sky_subframe[j, i_pix])
                    elif n_near > 0:
                        ssum += _interp_nearest_good_pixel(
                            sky_subframe, goodpixelmask, j, i_pix, n_near
                        )
                spec_arr[j] = ssum
    else:
        spec_arr = np.array(spectrum, dtype=np.float64, copy=True).reshape(
            spectral_size
        )
        spec_arr[~np.isfinite(spec_arr)] = 0.0

    # Define new indices (in Marsh's appendix):
    N = pord + 1
    mm = np.tile(np.arange(N).reshape(N, 1), (npoly)).ravel()
    nn = mm.copy()
    ll = np.tile(np.arange(npoly), N)
    kk = ll.copy()
    pp = N * ll + mm
    qq = N * kk + nn

    ii = np.arange(spatial_size, dtype=np.float64)
    jjnorm = np.linspace(-1.0, 1.0, spectral_size)
    _pow = np.arange(2 * N - 1).reshape(2 * N - 1, 1, 1)
    jjnorm_pow = jjnorm.reshape(1, 1, spectral_size) ** _pow

    # Marsh eq. 9, symmetric polynomial centers around the trace
    poly_centers = trace_arr.reshape(spectral_size, 1) + polyspacing * (
        np.arange(npoly, dtype=np.float64) - 0.5 * (npoly - 1)
    )

    is_linear = qmode in ("fast-linear", "slow-linear")

    # Marsh eq. 11, defining Q_kij
    if qmode == "fast-nearest":
        cap = min(1.0, polyspacing)
        diff = np.abs(
            (poly_centers - ii.reshape(spatial_size, 1, 1)).transpose(2, 0, 1)
        )
        Q = np.maximum(0.0, np.minimum(cap, 0.5 * (polyspacing + 1.0) - diff))

    elif qmode == "slow-linear":
        invs = 1.0 / polyspacing
        poly_centers_over_s = poly_centers / polyspacing
        xps_mat = poly_centers + polyspacing
        xms_mat = poly_centers - polyspacing
        Q = np.zeros((npoly, spatial_size, spectral_size), dtype=np.float64)
        for i_pix in range(spatial_size):
            ip05 = i_pix + 0.5
            im05 = i_pix - 0.5
            for j in range(spectral_size):
                for k in range(npoly):
                    xkj = poly_centers[j, k]
                    xkjs = poly_centers_over_s[j, k]
                    xps = xps_mat[j, k]
                    xms = xms_mat[j, k]

                    if (ip05 <= xms) or (im05 >= xps):
                        qval = 0.0
                    elif im05 > xkj:
                        lim1 = im05
                        lim2 = min(ip05, xps)
                        qval = (lim2 - lim1) * (
                            1.0 + xkjs - 0.5 * invs * (lim1 + lim2)
                        )
                    elif ip05 < xkj:
                        lim1 = max(im05, xms)
                        lim2 = ip05
                        qval = (lim2 - lim1) * (
                            1.0 - xkjs + 0.5 * invs * (lim1 + lim2)
                        )
                    else:
                        lim1 = max(im05, xms)
                        lim2 = min(ip05, xps)
                        qval = (
                            lim2
                            - lim1
                            + invs
                            * (
                                xkj * (-xkj + lim1 + lim2)
                                - 0.5 * (lim1 * lim1 + lim2 * lim2)
                            )
                        )
                    Q[k, i_pix, j] = max(0.0, qval)

    elif qmode == "fast-linear":
        invs = 1.0 / polyspacing
        xps_mat = poly_centers + polyspacing
        Q = np.zeros((npoly, spatial_size, spectral_size), dtype=np.float64)
        ip05_vec = np.tile(
            np.arange(spatial_size, dtype=np.float64) + 0.5, (npoly, 1)
        )
        im05_vec = ip05_vec - 1.0
        for j in range(spectral_size):
            xkj_vec = np.tile(
                poly_centers[j, :].reshape(npoly, 1), (1, spatial_size)
            )
            xps_vec = np.tile(
                xps_mat[j, :].reshape(npoly, 1), (1, spatial_size)
            )
            xms_vec = xps_vec - 2.0 * polyspacing

            ind00 = (ip05_vec <= xms_vec) | (im05_vec >= xps_vec)
            ind11 = (im05_vec > xkj_vec) & ~ind00
            ind22 = (ip05_vec < xkj_vec) & ~ind00
            ind33 = ~(ind00 | ind11 | ind22)
            ind11 = ind11.nonzero()
            ind22 = ind22.nonzero()
            ind33 = ind33.nonzero()

            n_ind11 = len(ind11[0])
            n_ind22 = len(ind22[0])
            n_ind33 = len(ind33[0])

            if n_ind11 > 0:
                ind11_3d = ind11 + (np.full(n_ind11, j, dtype=int),)
                lim2_ind11 = np.minimum(ip05_vec[ind11], xps_vec[ind11])
                Q[ind11_3d] = np.maximum(
                    0.0,
                    (lim2_ind11 - im05_vec[ind11])
                    * invs
                    * (
                        polyspacing
                        + xkj_vec[ind11]
                        - 0.5 * (im05_vec[ind11] + lim2_ind11)
                    ),
                )

            if n_ind22 > 0:
                ind22_3d = ind22 + (np.full(n_ind22, j, dtype=int),)
                lim1_ind22 = np.maximum(im05_vec[ind22], xms_vec[ind22])
                Q[ind22_3d] = np.maximum(
                    0.0,
                    (ip05_vec[ind22] - lim1_ind22)
                    * invs
                    * (
                        polyspacing
                        - xkj_vec[ind22]
                        + 0.5 * (ip05_vec[ind22] + lim1_ind22)
                    ),
                )

            if n_ind33 > 0:
                ind33_3d = ind33 + (np.full(n_ind33, j, dtype=int),)
                lim1_ind33 = np.maximum(im05_vec[ind33], xms_vec[ind33])
                lim2_ind33 = np.minimum(ip05_vec[ind33], xps_vec[ind33])
                Q[ind33_3d] = np.maximum(
                    0.0,
                    (lim2_ind33 - lim1_ind33)
                    + invs
                    * (
                        xkj_vec[ind33]
                        * (-xkj_vec[ind33] + lim1_ind33 + lim2_ind33)
                        - 0.5
                        * (lim1_ind33 * lim1_ind33 + lim2_ind33 * lim2_ind33)
                    ),
                )

    else:
        cap = min(1.0, polyspacing)
        Q = np.zeros((npoly, spatial_size, spectral_size), dtype=np.float64)
        for k in range(npoly):
            for i_pix in range(spatial_size):
                for j in range(spectral_size):
                    Q[k, i_pix, j] = max(
                        0.0,
                        min(
                            cap,
                            0.5 * (polyspacing + 1.0)
                            - abs(poly_centers[j, k] - i_pix),
                        ),
                    )

    spectrum_marsh = np.zeros(spectral_size, dtype=np.float64)
    spectrum_err_marsh = np.full(spectral_size, 9e9, dtype=np.float64)
    is_optimal = np.zeros(spectral_size, dtype=bool)
    profile = np.zeros((spatial_size, spectral_size), dtype=np.float64)
    variance0 = np.abs(residual_frame) + readnoise**2

    # Find spatial columns with non-zero polynomial support
    q_mask = Q.sum(0).transpose() > 0.0
    q_ind = q_mask.transpose().nonzero()
    if q_ind[0].size == 0:
        return (
            spectrum_marsh,
            spectrum_err_marsh,
            is_optimal,
            profile.T,
            variance0,
        )

    q_cols = [int(q_ind[0].min()), int(q_ind[0].max())]
    q_sm = Q[:, q_cols[0] : q_cols[1] + 1, :]

    # Exact polynomial overlap distance bound:
    # linear: |k - l| < 2 + 1/S; nearest: |k - l| < 1 + 1/S
    dk_bound = (2.0 if is_linear else 1.0) + 1.0 / polyspacing

    new_bad_pixels = True
    iteration = 0
    max_iter_int = max(1, int(max_iter))
    cr_thresh = float(cosmicray_sigma) ** 2.0
    nreject_int = int(nreject)

    while new_bad_pixels and (iteration < max_iter_int):
        iteration += 1

        # Compute inverse variance weights directly (0 for bad pixels)
        inv_var = np.where(
            goodpixelmask & np.isfinite(variance) & (variance > 0.0),
            1.0 / np.where(variance > 0.0, variance, 1.0),
            0.0,
        )
        spec_col = spec_arr.reshape(spectral_size, 1)
        inv_e_variance = (spec_col**2 * inv_var).transpose()
        weighted_e = (sky_subframe * spec_col * inv_var).transpose()
        inv_e_variance_subset = inv_e_variance[q_cols[0] : q_cols[1] + 1, :]
        weighted_e_subset = weighted_e[q_cols[0] : q_cols[1] + 1, :]

        # Define X vector (Marsh Eq. A3):
        X = np.zeros(N * npoly, dtype=np.float64)
        for q in qq:
            X[q] = (
                weighted_e_subset * q_sm[kk[q], :, :] * jjnorm_pow[nn[q]]
            ).sum()

        # Define C matrix (Marsh Eq. A3):
        C = np.zeros((N * npoly, N * npoly), dtype=np.float64)
        for p in pp:
            qp = q_sm[ll[p], :, :]
            for q in qq:
                if abs(kk[q] - ll[p]) < dk_bound:
                    if q >= p:
                        C[q, p] = (
                            q_sm[kk[q], :, :]
                            * qp
                            * jjnorm_pow[nn[q] + mm[p]]
                            * inv_e_variance_subset
                        ).sum()
                    if q > p:
                        C[p, q] = C[q, p]

        # Solve for the profile-polynomial coefficients (Marsh Eq. A4):
        b_soln = _solve_marsh_system(C, X)
        a_soln = b_soln.reshape(N, npoly).transpose()

        # Define G_kj, the profile-defining polynomials (Marsh Eq. 8)
        g_soln = np.zeros((npoly, spectral_size), dtype=np.float64)
        for k in range(npoly):
            g_soln[k] = np.polyval(a_soln[k, ::-1], jjnorm)

        # Compute the profile (Marsh eq. 6) and normalize it:
        for i_pix in range(spatial_size):
            profile[i_pix, :] = (Q[:, i_pix, :] * g_soln).sum(0)

        profile[profile < 0.0] = 0.0
        col_sum = np.nansum(profile, axis=0)
        valid_col = np.isfinite(col_sum) & (col_sum > 0.0)
        profile[:, valid_col] /= col_sum[valid_col]
        profile[:, ~valid_col] = 0.0
        profile[~np.isfinite(profile)] = 0.0

        # Step 6: Revise variance estimates
        model_spectrum = spec_col * profile.transpose()
        model_data = model_spectrum + residual_frame
        variance0 = np.abs(model_data) + readnoise**2

        # Detect cosmic-ray outliers among currently good trace pixels only,
        # rejecting at most one worst pixel per spectral column per iteration
        # (Marsh 1989, Section 2.2) so a single cosmic ray inflating a
        # column's spectrum cannot wipe out the entire column.
        active_mask = (
            goodpixelmask
            & q_mask
            & np.isfinite(frame)
            & np.isfinite(model_data)
            & (variance0 > 0.0)
        )
        outlier_variances = np.zeros_like(frame)
        outlier_variances[active_mask] = (
            frame[active_mask] - model_data[active_mask]
        ) ** 2 / variance0[active_mask]

        # Find the single worst outlier pixel in each spectral column
        col_worst_idx = np.argmax(outlier_variances, axis=1)
        col_worst_val = outlier_variances[
            np.arange(spectral_size), col_worst_idx
        ]
        col_has_outlier = active_mask[
            np.arange(spectral_size), col_worst_idx
        ] & (col_worst_val > cr_thresh)
        outlier_cols = np.flatnonzero(col_has_outlier)
        if (nreject_int > 0) and (outlier_cols.size > 0):
            if outlier_cols.size > nreject_int:
                vals = col_worst_val[outlier_cols]
                order = np.lexsort((outlier_cols, -vals))[:nreject_int]
                reject_cols = outlier_cols[order]
            else:
                reject_cols = outlier_cols
            goodpixelmask[reject_cols, col_worst_idx[reject_cols]] = False
            new_bad_pixels = True
        else:
            new_bad_pixels = False

        variance = variance0.copy()

        # Optimal Spectral Extraction (Horne Step 8) with goodpixelmask & bounds
        for j in range(spectral_size):
            lo = max(0, int(trace_arr[j]) - width_dn)
            hi = min(spatial_size, int(trace_arr[j]) + width_up + 1)
            if lo >= hi:
                spectrum_marsh[j] = 0.0
                spectrum_err_marsh[j] = 9e9
                is_optimal[j] = False
                continue

            P = profile[lo:hi, j]
            V = variance0[j, lo:hi]
            D = sky_subframe[j, lo:hi]
            M = goodpixelmask[j, lo:hi]

            valid = (
                M
                & np.isfinite(P)
                & np.isfinite(V)
                & (V > 0.0)
                & np.isfinite(D)
            )
            if not np.any(valid):
                spectrum_marsh[j] = 0.0
                spectrum_err_marsh[j] = 9e9
                is_optimal[j] = False
                continue

            P_v = P[valid]
            V_v = V[valid]
            D_v = D[valid]
            denom = float(np.sum((P_v * P_v) / V_v))

            if (not np.isfinite(denom)) or (denom <= 0.0):
                spectrum_marsh[j] = 0.0
                spectrum_err_marsh[j] = 9e9
                is_optimal[j] = False
            else:
                spectrum_marsh[j] = float(np.sum(P_v * D_v / V_v)) / denom
                spectrum_err_marsh[j] = float(
                    np.sqrt(max(0.0, float(np.sum(P_v)) / denom))
                )
                is_optimal[j] = True

        # Update spectrum estimate with cleaned extraction for next iteration
        if new_bad_pixels:
            spec_arr = np.where(is_optimal, spectrum_marsh, spec_arr)

    return (
        spectrum_marsh,
        spectrum_err_marsh,
        is_optimal,
        profile.T,
        variance0,
    )


def optimal_extraction_marsh89(
    frame,
    residual_frame: np.ndarray,
    variance: np.ndarray,
    trace: np.ndarray,
    spectrum: np.ndarray = None,
    readnoise: float = 0.0,
    apwidth: int = 7,
    goodpixelmask: np.ndarray = None,
    npoly: int = 21,
    polyspacing: float = 1,
    pord: int = 2,
    cosmicray_sigma: float = 5.0,
    qmode: str = "slow-nearest",
    nreject: int = 100,
    max_iter: int = 99,
):
    """
    Optimally extract curved spectra taken and updated from
    Ian Crossfield's code

    https://people.ucsc.edu/~ianc/python/_modules/spec.html#superExtract,
    following Marsh 1989.

    Parameters
    ----------
    frame: 2-d Numpy array (M, N)
        The calibrated frame from which to extract spectrum. In units
        of electrons count.
    residual_frame: 2-d Numpy array (M, N)
        The sky background only frame.
    variance: 2-d Numpy array (M, N)
        Variances of pixel values in 'frame'.
    trace: 1-d numpy array (N)
        Location of spectral trace.
    spectrum: 1-d numpy array (N) (Default: None)
        The extracted spectrum for initial guess. If None, an initial
        boxcar spectrum is computed around the trace.
    readnoise: float (Default: 0.0)
        Detector readnoise, in electrons.
    apwidth: int, list, tuple or numpy.ndarray (default: 7)
        The size of the aperture for extraction.
    goodpixelmask: 2-d numpy array (M, N) (Default: None)
        Equals 0 for bad pixels, 1 for good pixels
    npoly: int (Default: 21)
        Number of profile to be use for polynomial fitting to evaluate
        (Marsh's "K"). For symmetry, this should be odd.
    polyspacing: float (Default: 1)
        Spacing between profile polynomials, in pixels. (Marsh's "S").
        A few cursory tests suggests that the extraction precision
        (in the high S/N case) scales as S^-2 -- but the code slows down
        as S^2.
    pord: int (Default: 2)
        Order of profile polynomials; 1 = linear, etc.
    cosmicray_sigma: float (Default: 5.0)
        Sigma-clipping threshold for cleaning & cosmic-ray rejection.
    qmode: str (Default: 'slow-nearest')
        How to compute Marsh's Q-matrix. Valid inputs are 'fast-linear',
        'slow-linear', 'fast-nearest', and 'slow-nearest'. These select
        between various methods of integrating the nearest-neighbor or
        linear interpolation schemes as described by Marsh; the 'linear'
        methods are preferred for accuracy. Use 'slow' if you are
        running out of memory when using the 'fast' array-based methods.
    nreject: int (Default: 100)
        Number of outlier-pixels to reject at each iteration.
    max_iter: int (Default: 99)
        Maximum number of outlier-rejection iterations.

    Returns
    -------
    spectrum_marsh:
        The optimal signal.
    spectrum_err_marsh:
        The noise associated with the optimal signal.
    is_optimal:
        Boolean array indicating whether the extraction at each pixel was
        optimal or not.
    profile:
        The line spread functions of the extraction
    variance0:
        The variance in the extraction.

    """
    if _c_extraction is not None:
        return _c_extraction.optimal_extraction_marsh89(
            frame,
            residual_frame,
            variance,
            trace,
            spectrum,
            readnoise,
            apwidth,
            goodpixelmask,
            npoly,
            polyspacing,
            pord,
            cosmicray_sigma,
            qmode,
            nreject,
            max_iter,
        )
    return _optimal_extraction_marsh89_py(
        frame=frame,
        residual_frame=residual_frame,
        variance=variance,
        trace=trace,
        spectrum=spectrum,
        readnoise=readnoise,
        apwidth=apwidth,
        goodpixelmask=goodpixelmask,
        npoly=npoly,
        polyspacing=polyspacing,
        pord=pord,
        cosmicray_sigma=cosmicray_sigma,
        qmode=qmode,
        nreject=nreject,
        max_iter=max_iter,
    )
