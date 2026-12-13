import logging
from unittest.mock import Mock

import numpy as np
import pytest
from aspired.flux_calibration import FluxCalibration, StandardLibrary
from aspired.image_reduction import ImageReducer
from aspired.onedspec import OneDSpec
from aspired.plotting import FigureSpec, Panel, Trace, build_figure
from aspired.spectrum_oneD import SpectrumOneD
from aspired.twodspec import TwoDSpec
from aspired.wavelength_calibration import WavelengthCalibration
from astropy.io import fits


def test_standard_lookup_selects_correct_file_and_rejects_unknown_names():
    standards = StandardLibrary(verbose=False)
    matches, exact = standards.lookup_standard_libraries("bd254")
    assert exact
    assert ("bd254", "ingoke") in matches

    standards.load_standard("bd254", library="ing_oke")
    assert standards.designation == "bd254"
    assert standards.library == "ingoke"
    assert len(standards.standard_wave_true) > 0

    with pytest.raises(ValueError, match="similarity"):
        standards.lookup_standard_libraries("zzzzzzzzzzzz")
    with pytest.raises(ValueError, match="unavailable"):
        standards.load_standard("zzzzzzzzzzzz", library="ing_oke")
    with pytest.raises(ValueError, match="unavailable"):
        standards.load_standard("bd254", library="not_a_library")
    with pytest.raises(ValueError, match="unavailable"):
        standards.load_standard("bd254", library="esoxshooter")


def test_standard_catalog_entries_have_loadable_flux_and_mag_data():
    standards = StandardLibrary(verbose=False)
    entries = {}
    for (
        designation,
        libraries,
    ) in standards.designation_to_lib_filename.items():
        for library, filename in libraries.items():
            entries.setdefault((library, filename), designation)

    for (library, filename), designation in entries.items():
        assert designation in standards.lib_to_designation[library]
        standards.library = library
        standards.designation = designation
        for ftype in ("flux", "mag"):
            standards.ftype = ftype
            if library.startswith("ing"):
                standards._get_ing_standard()
            elif library.startswith("iraf"):
                standards._get_iraf_standard()
            else:
                standards._get_eso_standard()
            assert len(standards.standard_wave_true) > 0, (library, filename)
            assert np.isfinite(standards.standard_wave_true).all()
            assert np.isfinite(standards.standard_fluxmag_true).all()


def test_onedspec_wrappers_return_results():
    spectrum = OneDSpec(verbose=False)
    matches, exact = spectrum.lookup_standard_libraries("bd254")
    assert exact
    assert ("bd254", "ingoke") in matches

    expected_function = lambda wavelength: wavelength
    spectrum.standard_spectrum_list[0].count_continuum = np.ones(2)
    spectrum.standard_wavelength_calibrated = True
    spectrum.atmospheric_extinction_correction_available = True
    spectrum.fluxcal.get_sensitivity = Mock(return_value=expected_function)
    assert spectrum.get_sensitivity(return_function=True) is expected_function


def test_arc_and_flux_wrappers_return_requested_outputs_with_unique_names():
    spectrum = OneDSpec(verbose=False)
    spectrum._check_spec_id = Mock(return_value=[0])
    spectrum.science_spectrum_list = {0: Mock(peaks=[1])}
    spectrum.standard_spectrum_list = {0: Mock(peaks=[2])}
    spectrum.science_wavecal = {0: Mock()}
    spectrum.standard_wavecal = Mock()
    spectrum.science_arc_spec_available = True
    spectrum.standard_arc_spec_available = True
    spectrum.science_wavecal[0].find_arc_lines.return_value = "science arc"
    spectrum.standard_wavecal.find_arc_lines.return_value = "standard arc"

    result = spectrum.find_arc_lines(
        stype="science+standard",
        return_jsonstring=True,
        filename="arc",
    )
    assert result == ["science arc", "standard arc"]
    assert (
        spectrum.science_wavecal[0].find_arc_lines.call_args.kwargs["filename"]
        == "arc_science_0"
    )
    assert (
        spectrum.standard_wavecal.find_arc_lines.call_args.kwargs["filename"]
        == "arc_standard"
    )

    spectrum.sensitivity_curve_available = True
    spectrum.fluxcal.apply_flux_calibration = Mock(
        side_effect=["science figure", "standard figure"]
    )
    result = spectrum.apply_flux_calibration(
        stype="science+standard",
        return_figure=True,
        filename="calibration",
    )
    assert result == ["science figure", "standard figure"]
    calls = spectrum.fluxcal.apply_flux_calibration.call_args_list
    assert [call.kwargs["filename"] for call in calls] == [
        "calibration_science",
        "calibration_standard",
    ]


def test_wavecal_plot_search_space_returns_json():
    calibration = WavelengthCalibration(verbose=False)
    calibration.spectrum_oned.calibrator = Mock()
    calibration.spectrum_oned.calibrator.plot_search_space.return_value = "{}"
    assert calibration.plot_search_space(return_jsonstring=True) == "{}"


def test_flux_calibration_accepts_missing_optional_uncertainties():
    spectrum = SpectrumOneD(verbose=False)
    spectrum.add_count(np.array([1.0, 2.0, 3.0]))
    spectrum.add_wavelength(np.array([4000.0, 5000.0, 6000.0]))
    spectrum.count_err = None
    spectrum.count_sky = None
    calibration = FluxCalibration(verbose=False)
    calibration.spectrum_oned.add_sensitivity_func(
        lambda wavelength: np.zeros_like(wavelength)
    )
    calibration.apply_flux_calibration(spectrum, inspect=False)
    np.testing.assert_array_equal(spectrum.flux, spectrum.count)
    assert spectrum.flux_err is None
    assert spectrum.flux_sky is None


def test_spectrum_exports_accept_bare_and_dotted_filenames(
    tmp_path, monkeypatch
):
    spectrum = SpectrumOneD(verbose=False)
    spectrum.add_count(np.array([1.0, 2.0, 3.0]))
    spectrum.save_fits("count", str(tmp_path / "run.v1"), create_folder=True)
    spectrum.save_csv("count", str(tmp_path / "run.v1"), create_folder=True)
    assert (tmp_path / "run.v1.fits").exists()
    assert (tmp_path / "run.v1_count.csv").exists()

    monkeypatch.chdir(tmp_path)
    spectrum.save_fits("count", "local", create_folder=True)
    spectrum.save_csv("count", "local", create_folder=True)
    assert (tmp_path / "local.fits").exists()
    assert (tmp_path / "local_count.csv").exists()

    calibration = FluxCalibration(verbose=False)
    calibration.spectrum_oned = Mock()
    calibration.save_fits(output="count", filename="run.v1")
    assert (
        calibration.spectrum_oned.save_fits.call_args.kwargs["filename"]
        == "run.v1"
    )


def test_image_filelist_validation_and_single_row_array(tmp_path):
    reducer = ImageReducer(verbose=False)
    filelist = np.array(["light", str(tmp_path / "light.fits")])
    reducer.add_filelist(filelist, auto_load=False)
    assert reducer.light_list.tolist() == [str(tmp_path / "light.fits")]
    with pytest.raises(ValueError, match="ftype"):
        reducer.add_filelist(filelist, ftype="other", auto_load=False)


def test_reloading_image_filelist_replaces_previous_frames(tmp_path):
    first_path = tmp_path / "first.fits"
    second_path = tmp_path / "second.fits"
    fits.PrimaryHDU(np.ones((5, 5))).writeto(first_path)
    fits.PrimaryHDU(np.full((5, 5), 2.0)).writeto(second_path)
    reducer = ImageReducer(verbose=False)
    reducer.add_filelist(np.array(["light", str(first_path)]))
    reducer.add_filelist(np.array(["light", str(second_path)]))
    assert len(reducer.light_ccddata) == 1
    assert len(reducer.light_header) == 1
    assert reducer.light_filename == ["second.fits"]
    np.testing.assert_array_equal(
        reducer.light_ccddata[0].data, np.full((5, 5), 2.0)
    )


def test_image_filelist_records_native_basenames_for_all_frame_types(tmp_path):
    frame_types = ("light", "arc", "dark", "flat", "bias")
    filelist = []
    for frame_type in frame_types:
        path = tmp_path / f"{frame_type}.fits"
        fits.PrimaryHDU(np.ones((5, 5))).writeto(path)
        filelist.append((frame_type, str(path)))

    reducer = ImageReducer(verbose=False)
    reducer.add_filelist(np.array(filelist, dtype=object))

    for frame_type in frame_types:
        assert getattr(reducer, f"{frame_type}_filename") == [
            f"{frame_type}.fits"
        ]


def test_twodspec_rejects_one_dimensional_fits(tmp_path):
    path = tmp_path / "vector.fits"
    fits.PrimaryHDU(np.arange(5)).writeto(path)
    spectrum = TwoDSpec(verbose=False)
    with pytest.raises(ValueError, match="2D image"):
        spectrum.add_bad_mask(str(path))
    with pytest.raises(ValueError, match="2D image"):
        spectrum.add_arc(str(path))


def test_plotly_scale_menu_preserves_figure_title():
    spec = FigureSpec(
        panels=[Panel(traces=[Trace(x=[1, 2], y=[3, 4])])],
        title="Science spectrum",
        scale_toggle=True,
    )
    figure = build_figure(spec, "plotly")
    menu = figure.layout.updatemenus[0]
    assert menu.active == 1
    assert figure.layout.title.text == "Science spectrum"
    assert "title.text" not in menu.buttons[0].args[0]

    spec.panels[0].yscale = "log"
    assert build_figure(spec, "plotly").layout.updatemenus[0].active == 0


def test_replacing_logger_closes_previous_file(tmp_path):
    name = "aspired_regression_logger"
    first = StandardLibrary(
        verbose=False,
        logger_name=name,
        log_file_folder=str(tmp_path),
        log_file_name="first.log",
    )
    second = StandardLibrary(
        verbose=False,
        logger_name=name,
        log_file_folder=str(tmp_path),
        log_file_name="second.log",
    )
    assert first.handler.stream is None
    assert second.handler.stream is not None
    second.logger.removeHandler(second.handler)
    second.handler.close()
    logging.getLogger(name).handlers.clear()
