#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Functions for spectral extraction"""

import numpy as np

from . import _extraction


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
    return _extraction.tophat_extraction(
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
    return _extraction.optimal_extraction_horne86(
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
    return _extraction.optimal_extraction_marsh89(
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
