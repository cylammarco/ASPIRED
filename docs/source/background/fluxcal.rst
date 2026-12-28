Flux Calibration
================

Aperture Flux Correction
------------------------
Horne86 extraction normalises the spatial profile over the supplied aperture.
Consequently, a narrow aperture, or any aperture that does not "fully" cover the
profile, returns the flux enclosed by that aperture rather than the total flux.
With ``model="gauss"``, a fitted Gaussian line-spread function
can estimate the missing flux fraction.

Set ``flux_correction=True`` to apply a pixel-wise correction from the Gaussian
cumulative distribution function during Horne86 extraction:

.. code-block:: python

  twodspec.ap_trace()
  twodspec.ap_extract(
     apwidth=1,
     optimal=True,
     algorithm="horne86",
     model="gauss",
     flux_correction=True,
  )

The default, ``flux_correction=False``, preserves aperture-enclosed flux. A
positive number supplies a fixed multiplicative correction and is available to
all extraction algorithms:

.. code-block:: python

  twodspec.ap_extract(
     apwidth=1,
     optimal=True,
     algorithm="horne86",
     model="gauss",
     flux_correction=1.12,
  )

The fixed factor scales both ``count`` and ``count_err``. It is useful when an
independent calibration supplies the aperture coverage, but it cannot follow
pixel-to-pixel changes in trace centring. Inspect the fitted Gaussian before
using automatic correction, especially for a non-Gaussian line-spread function.

Demonstration
~~~~~~~~~~~~~
The :download:`flux-correction plotting script <../../../other_scripts/flux_correction_demo.py>`
uses ``test/test_data/v_s_20180810_27_1_0_0.fits.gz`` to compare no correction,
automatic Gaussian correction, a ground truth factor calibrated against a
wide-aperture (10 pixels) reference, and a factor that is deliberately 10
percent too low for several extraction half-widths. The wide-aperture reference
only provides a known-correct factor for this demonstration. Run the script from
the repository with:

.. code-block:: bash

  python other_scripts/flux_correction_demo.py

.. image:: ../_static/fig_07_flux_correction_spectra.png

.. image:: ../_static/fig_08_flux_correction_summary.png

Standard Stars
--------------
The flux and magnitude of the standard stars available in `iraf <https://github.com/iraf-community/iraf>`_ and on `ESO <https://www.eso.org/sci/observing/tools/standards/spectra.html>`_ are all included in this pakcage. We call these values the *template* hereafter.

Sensitivity Curve
-----------------
.. note::

  Sensitivity curves can only be computed if both the standard and observations are wavelength calibrated.

The sensitivity curve is the ratio of the literature flux from the standard star
to the observed count rate, fitted in ``log10(sensitivity)`` space so that
multiplicative flux scaling is preserved. Rather than smoothing the observed
counts before dividing (which distorts absorption lines and steep feature
edges), ASPIRED matches the observed spectrum and template directly:

- When the literature standard is coarser than the observation, observed counts
  are averaged with exact pixel-overlap integration over the standard table's
  recorded bandpass widths (avoiding nearby absorption lines and preserving
  boundary knots).
- When the literature template is finer than the observation and ``smooth=True``
  with ``match_lsf=True``, the template is automatically Gaussian-broadened to
  match the observed instrumental line-spread function before flux-conserving
  resampling with ``spectresc.spectres()``.
- On dense grids with ``method="interpolate"`` and ``smooth=True``, the
  ``log10(sensitivity)`` curve is fitted with an edge-preserving adaptive
  penalized B-spline: multi-scale Hampel filtering (with linear boundary
  extrapolation) and template gradient/curvature weighting suppress sharp
  absorption-line residuals, cosmic rays, and unmasked telluric bumps, while
  GCV-selected smoothing with IRLS adaptive curvature penalties tracks rapid
  changes at the edges of broad instrumental features (such as dichroic edges
  or steep blue/red cutoffs) without ringing.
- On sparse continuum-bandpass tables (or with ``method="pchip"`` or
  ``smooth=False``), shape-preserving PCHIP interpolation avoids spline
  overshoot. With ``method="polynomial"``, a numerically well-conditioned
  Chebyshev polynomial is fitted on the normalized wavelength domain with
  robust IRLS weighting. All methods use smooth linear extrapolation outside
  the measured wavelength bounds.

The standard observation is corrected to airmass 1.0 before the sensitivity
curve is computed. ASPIRED uses the effective airmass from the spectrum, which
can be set with ``onedspec.add_airmass(..., stype="standard")``; if it is not
set, it reads the ``AIRMASS`` header keyword by default and then assumes
airmass 1.0 if the keyword is missing. Pass ``airmass_keyword="KEYWORD"`` to
``onedspec.get_sensitivity()`` to select another header keyword. The
atmospheric extinction law defaults to ORM and can be changed with
``onedspec.set_atmospheric_extinction()``.

After flux calibration, ``onedspec.apply_atmospheric_extinction_correction()``
corrects each science spectrum to the same airmass 1.0 reference. Its
``science_airmass`` argument can override the effective science airmass, which
otherwise comes from ``onedspec.add_airmass(..., stype="science")`` or the
``AIRMASS`` header. The
``standard_airmass`` argument is retained for compatibility but is ignored;
set the standard airmass before computing the sensitivity curve instead.

.. image:: ../_static/fig_06_flux_calibration_diagnostics.jpg

Comparison: Version <0.6 vs >=0.6
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
In ASPIRED version ``<0.6``, ``FluxCalibration.get_sensitivity()`` applied
``lowess(frac=0.1)`` to the observed counts before dividing by the literature
template, resampled onto coarse tables with midpoint-to-midpoint ``spectres``
(ignoring literature bandpass widths), patched ``mask_range`` with a 3-pixel
linear chord, and interpolated ``log10(sensitivity)`` with an exact cubic
spline (``splrep`` with ``s=0``). When the standard star or spectrograph
throughput varied rapidly—due to sharp or broad absorption lines, a Balmer
jump, resolution mismatch, or steep instrumental passband edges—this imprinted
15–66% artifacts into the sensitivity curve and caused 14×–250× cubic
extrapolation blow-ups near the wavelength boundaries.

From version ``>=0.6``, matching is performed directly in ``log10(sensitivity)``
space using bandpass-overlap integration or automatic Gaussian LSF matching,
direct telluric exclusion, multi-scale Hampel outlier rejection, and
edge-preserving adaptive penalized B-spline / PCHIP / Chebyshev fitting with
linear edge extrapolation. The
:download:`sensitivity comparison script <../../../other_scripts/sensitivity_comparison_demo.py>`
reproduces the figures below from the repository root with:

.. code-block:: bash

  python other_scripts/sensitivity_comparison_demo.py

.. list-table:: Sensitivity error comparison (version ``<0.6`` vs ``>=0.6``)
   :header-rows: 1
   :widths: 44 14 14 14 14

   * - Test scenario
     - ``<0.6`` p95
     - ``<0.6`` max
     - ``>=0.6`` p95
     - ``>=0.6`` max
   * - GD 71 (``esowdstan``, broad WD Balmer lines)
     - 8.49%
     - 29.66%
     - 1.69%
     - 3.57%
   * - EG 274 (``esoxshooter``, 180× LSF mismatch)
     - 13.38%
     - 47.80%
     - 1.72%
     - 3.68%
   * - Vega (``esowdstan``, Balmer jump + deep lines)
     - 15.80%
     - 21.32%
     - 0.57%
     - 2.31%
   * - Broad flat-top passband (50–60 Å steep edges)
     - 26.46%
     - 60.32%
     - 0.92%
     - 2.15%
   * - Ultra-steep 20 Å dichroic step (+60%)
     - 11.89%
     - 29.42%
     - 1.81%
     - 4.09%
   * - Narrow lines + 250 Å steep-edge trough (+2 Å shift)
     - 31.71%
     - 66.06%
     - 1.39%
     - 5.20%
   * - GD 71 + 3 Å wavelength offset
     - 7.61%
     - 29.52%
     - 1.89%
     - 3.82%
   * - GD 71 low S/N (SNR = 15)
     - 7.26%
     - 28.58%
     - 3.15%
     - 5.08%

On resolved standard templates with strong Balmer absorption lines, large
template-to-instrument resolution mismatch, or a sharp Balmer jump, version
``>=0.6`` eliminates the 20–48% absorption-line spikes present in version
``<0.6`` and keeps residuals within the ±2% band across the continuum:

.. image:: ../_static/fig_09_sensitivity_absorption_features.png

Across rapid instrumental transitions (50–60 Å passband cutoffs and a 20 Å
dichroic cliff) and broad 250 Å flat-bottom absorption troughs with steep
12 Å edges, adaptive curvature penalties follow steep throughput edges without
ringing while rejecting sharp line cores and wavelength-shift dipoles:

.. image:: ../_static/fig_10_sensitivity_rapid_edges.png

On the real SPRAT test-case spectra (``Hiltner 102`` calibrated against Stone
1977 ``ingsto`` 49/98 Å bandpasses, applied to ``LHS 6328``), bandpass-overlap
integration rescues the 3704 Å and 8090 Å edge knots, leave-one-out checking
rejects the noisy 3862 Å knot, and linear edge extrapolation eliminates the
version ``<0.6`` blue- and red-edge blow-ups:

.. image:: ../_static/fig_11_sensitivity_sprat_hiltner102.png

Under 3 Å wavelength offsets, low S/N, and unmasked cosmic rays or H₂O bands,
version ``>=0.6`` remains stable; panel (d) also illustrates why the default
adaptive P-spline (``method="interpolate"``) tracks localized steep dichroic
edges better than global Chebyshev polynomials or unsmoothed PCHIP:

.. image:: ../_static/fig_12_sensitivity_robustness.png

Masking
-------
Wavelength ranges can be masked when computing the sensitivity curve, for example, over the range of Telluric absorption lines.
The default masking ranges are 6850--6960 and 7580--7700 A. Pixels inside the masked ranges are excluded directly from the sensitivity fit so that the smooth sensitivity curve bridges telluric gaps without introducing linear-patching kinks. All masking ranges can be customised via ``mask_range``.
The telluric mask provided can also be used to derive the telluric profile and then perform the telluric absorption correction.
