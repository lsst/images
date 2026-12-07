# This file is part of lsst-images.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# Use of this source code is governed by a 3-clause BSD-style
# license that can be found in the LICENSE file.
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import astropy.io.fits
import click
import click.testing
import pytest
from click.testing import CliRunner

from lsst.images import fits as images_fits
from lsst.images.cli import main
from lsst.images.serialization import backend_for_path
from lsst.images.tests import current_fixture_path, get_dp2_exposure_record

FIXTURE_DIR = Path(__file__).parent / "data" / "schemas"


@pytest.fixture(scope="session")
def external_data_dir() -> str:
    """Return the external test-data directory path, skipping if unset."""
    if (result := os.environ.get("TESTDATA_IMAGES_DIR")) is None:
        pytest.skip("TESTDATA_IMAGES_DIR is not set.")
    return result


def _make_cli_input(tmp_path: Path) -> str:
    """Return the path to a minimal FITS file written under tmp_path."""
    path = str(tmp_path / "in.fits")
    astropy.io.fits.PrimaryHDU().writeto(path)
    return path


def _make_detect_file(tmp_path: Path, dataset_type: str | None) -> str:
    """Return a path to a FITS file with LSST BUTLER DATASETTYPE set to
    dataset_type.
    """
    name = dataset_type.replace(" ", "_") if dataset_type is not None else "none"
    path = str(tmp_path / f"detect_{name}.fits")
    hdu = astropy.io.fits.PrimaryHDU()
    with images_fits.suppress_fits_card_warnings():
        if dataset_type is not None:
            hdu.header["LSST BUTLER DATASETTYPE"] = dataset_type
        hdu.writeto(path)
    return path


def test_detect_visit_image(tmp_path: Path) -> None:
    """Test that detect_legacy_type identifies visit_image and
    preliminary_visit_image.
    """
    from lsst.images.cli._convert import detect_legacy_type

    assert detect_legacy_type(_make_detect_file(tmp_path, "visit_image")) == "visit_image"
    assert detect_legacy_type(_make_detect_file(tmp_path, "preliminary_visit_image")) == "visit_image"


def test_detect_cell_coadd(tmp_path: Path) -> None:
    """Test that detect_legacy_type identifies deep_coadd_cell_predetection as
    cell_coadd.
    """
    from lsst.images.cli._convert import detect_legacy_type

    assert detect_legacy_type(_make_detect_file(tmp_path, "deep_coadd_cell_predetection")) == "cell_coadd"


def test_detect_indeterminate(tmp_path: Path) -> None:
    """Test that detect_legacy_type returns None for unknown or absent dataset-
    type headers.
    """
    from lsst.images.cli._convert import detect_legacy_type

    assert detect_legacy_type(_make_detect_file(tmp_path, None)) is None
    assert detect_legacy_type(_make_detect_file(tmp_path, "camera")) is None


def test_detect_visit_image_fixture(tmp_path: Path, external_data_dir: str) -> None:
    """Test that detect_legacy_type detects a real legacy visit-image fixture
    file.
    """
    from lsst.images.cli._convert import detect_legacy_type

    path = os.path.join(external_data_dir, "dp2", "legacy", "visit_image.fits")
    assert detect_legacy_type(path) == "visit_image"


def test_convert_visit_image_to_json(tmp_path: Path, external_data_dir: str) -> None:
    """Test that convert produces a valid visit_image JSON file from a legacy
    FITS fixture.
    """
    pytest.importorskip("lsst.afw.image")
    from lsst.daf.butler.tests import makeTestRepo

    repo_dir = tmp_path / "repo"
    with makeTestRepo(repo_dir) as butler:
        universe = butler.dimensions
        exposure_record = get_dp2_exposure_record(universe)
        instrument = exposure_record.instrument
        # Records for dimensions that exposure requires or implies must exist
        # first.
        butler.registry.insertDimensionData(universe["instrument"], {"name": instrument})
        butler.registry.insertDimensionData(
            universe["day_obs"], {"instrument": instrument, "day_obs": exposure_record.day_obs}
        )
        butler.registry.insertDimensionData(
            universe["group"], {"instrument": instrument, "name": exposure_record.group}
        )
        butler.registry.insertDimensionData(
            universe["physical_filter"],
            {"instrument": instrument, "name": exposure_record.physical_filter, "band": "r"},
        )
        butler.registry.insertDimensionData(universe["exposure"], exposure_record.toDict())
    src = os.path.join(external_data_dir, "dp2", "legacy", "visit_image.fits")
    out = str(tmp_path / "converted.json")
    result = CliRunner().invoke(
        main,
        [
            "convert",
            src,
            out,
            "--butler",
            str(repo_dir),
            "--instrument",
            instrument,
            "--exposure",
            str(exposure_record.id),
        ],
    )
    assert result.exit_code == 0, result.output
    info = backend_for_path(out).input_archive.get_basic_info(out)
    assert info.schema_name == "visit_image"


def test_convert_visit_image_without_record(tmp_path: Path, external_data_dir: str) -> None:
    """Test that convert accepts a visit image without --butler/--exposure,
    producing a valid file with a degraded (record-less) ObservationInfo.
    """
    pytest.importorskip("lsst.afw.image")
    src = os.path.join(external_data_dir, "dp2", "legacy", "visit_image.fits")
    out = str(tmp_path / "norecord.json")
    result = CliRunner().invoke(main, ["convert", src, out])
    assert result.exit_code == 0, result.output
    info = backend_for_path(out).input_archive.get_basic_info(out)
    assert info.schema_name == "visit_image"


@pytest.mark.parametrize(
    ("extra_args", "expected_error"),
    [
        (["--butler", "/nonexistent/repo"], "must be given together"),
        (["--butler", "/nonexistent/repo", "--exposure", "123"], "require --instrument"),
        (["--instrument", "LSSTCam"], "no effect"),
    ],
)
def test_convert_record_option_combinations(
    tmp_path: Path, external_data_dir: str, extra_args: list[str], expected_error: str
) -> None:
    """Test that convert rejects incoherent exposure-record option
    combinations before touching any repository.
    """
    pytest.importorskip("lsst.afw.image")
    src = os.path.join(external_data_dir, "dp2", "legacy", "visit_image.fits")
    out = str(tmp_path / "combos.json")
    result = CliRunner().invoke(main, ["convert", src, out, *extra_args])
    assert result.exit_code != 0
    assert expected_error in result.output


def test_convert_refuses_existing_output(tmp_path: Path, external_data_dir: str) -> None:
    """Test that convert refuses to overwrite an existing output file without
    --overwrite.
    """
    pytest.importorskip("lsst.afw.image")
    src = os.path.join(external_data_dir, "dp2", "legacy", "visit_image.fits")
    out = str(tmp_path / "exists.json")
    with open(out, "w") as stream:
        stream.write("{}")
    result = CliRunner().invoke(main, ["convert", src, out])
    assert result.exit_code != 0
    assert "--overwrite" in result.output


def test_convert_cell_coadd_to_json(tmp_path: Path, external_data_dir: str) -> None:
    """Test that convert produces a valid cell_coadd JSON file from a legacy
    FITS MultipleCellCoadd.
    """
    pytest.importorskip("lsst.cell_coadds")
    legacy_dir = os.path.join(external_data_dir, "dp2", "legacy")
    src = os.path.join(legacy_dir, "deep_coadd_cell_predetection.fits")
    skymap = os.path.join(legacy_dir, "skyMap.pickle")
    out = str(tmp_path / "coadd.json")
    result = CliRunner().invoke(main, ["convert", src, out, "--type", "cell_coadd", "--skymap", skymap])
    assert result.exit_code == 0, result.output
    info = backend_for_path(out).input_archive.get_basic_info(out)
    assert info.schema_name == "cell_coadd"


def test_convert_cell_coadd_requires_skymap(tmp_path: Path, external_data_dir: str) -> None:
    """Test that convert fails with a helpful message when --skymap is missing
    for cell_coadd.
    """
    pytest.importorskip("lsst.cell_coadds")
    src = os.path.join(external_data_dir, "dp2", "legacy", "deep_coadd_cell_predetection.fits")
    out = str(tmp_path / "coadd.json")
    result = CliRunner().invoke(main, ["convert", src, out, "--type", "cell_coadd"])
    assert result.exit_code != 0
    assert "--skymap" in result.output


def test_preserve_quantization_default_is_true() -> None:
    """Test that the --preserve-quantization option defaults to True."""
    from lsst.images.cli._convert import convert

    option = next(p for p in convert.params if p.name == "preserve_quantization")
    assert option.default is True


def test_preserve_quantization_explicit_flag_rejected_for_cell_coadd(tmp_path: Path) -> None:
    """Test that explicitly passing --preserve-quantization is rejected for
    cell_coadd conversions.
    """
    src = _make_cli_input(tmp_path)
    out = str(tmp_path / "out.json")
    result = CliRunner().invoke(
        main, ["convert", src, out, "--type", "cell_coadd", "--preserve-quantization"]
    )
    assert result.exit_code != 0
    assert "preserve-quantization" in result.output


def test_preserve_quantization_default_does_not_reject_cell_coadd(tmp_path: Path) -> None:
    """Test that the --preserve-quantization option default doesn't get in the
    way of cell-coadd conversion.
    """
    src = _make_cli_input(tmp_path)
    out = str(tmp_path / "out.json")
    result = CliRunner().invoke(main, ["convert", src, out, "--type", "cell_coadd"])
    assert "preserve-quantization" not in result.output


def test_preserve_quantization_forwarded_to_read_legacy() -> None:
    """Test that _read_legacy forwards preserve_quantization=True and the
    resolved exposure record to VisitImage.read_legacy.
    """
    from lsst.images.cli._convert import _read_legacy

    with (
        mock.patch("lsst.images.cli._convert._fetch_exposure_record") as resolve,
        mock.patch("lsst.images.VisitImage.read_legacy") as read_legacy,
    ):
        resolve.return_value = mock.sentinel.record
        _read_legacy("in.fits", "visit_image", None, "repo", None, True, instrument="LSSTCam", exposure=42)
    read_legacy.assert_called_once_with(
        "in.fits", preserve_quantization=True, exposure_record=mock.sentinel.record
    )


def test_rejects_identical_paths(tmp_path: Path) -> None:
    """Test that 'convert' rejects identical src and dst paths even with
    --overwrite.
    """
    path = _make_cli_input(tmp_path)
    result = CliRunner().invoke(main, ["convert", path, path, "--type", "visit_image", "--overwrite"])
    assert result.exit_code != 0
    assert "different" in result.output
    assert os.path.exists(path)


def test_preserves_existing_output_on_read_failure(tmp_path: Path) -> None:
    """Test that 'convert' leaves the existing output file intact when
    read_legacy raises.
    """
    src = _make_cli_input(tmp_path)
    out = str(tmp_path / "out.json")
    with open(out, "w") as stream:
        stream.write("ORIGINAL")
    with mock.patch(
        "lsst.images.cli._convert._read_legacy",
        side_effect=click.ClickException("boom"),
    ):
        result = CliRunner().invoke(main, ["convert", src, out, "--type", "visit_image", "--overwrite"])
    assert result.exit_code != 0
    with open(out) as stream:
        assert stream.read() == "ORIGINAL"


def test_subcommands_present() -> None:
    """Test that the minify, reformat, extract-test-data, verify-rewrite, and
    fuzz-masked-image are listed by --help.
    """
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0, result.output
    assert "minify" in result.output
    assert "reformat" in result.output
    assert "extract-test-data" in result.output
    assert "verify-rewrite" in result.output
    assert "fuzz-masked-image" in result.output


def test_extract_test_data_help() -> None:
    """Verify extract-test-data --help exits cleanly."""
    result = CliRunner().invoke(main, ["extract-test-data", "--help"])
    assert result.exit_code == 0, result.output


def test_verify_rewrite_help() -> None:
    """Verify verify-rewrite loads with core deps only."""
    result = CliRunner().invoke(main, ["verify-rewrite", "--help"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "args",
    [
        ["-h"],
        ["convert", "-h"],
        ["inspect", "-h"],
        ["minify", "-h"],
        ["reformat", "-h"],
        ["extract-test-data", "-h"],
        ["extract-test-data", "dp2", "-h"],
        ["verify-rewrite", "-h"],
        ["fuzz-masked-image", "-h"],
        ["schemas", "-h"],
        ["schemas", "write", "-h"],
        ["schemas", "check", "-h"],
        ["fixtures", "-h"],
        ["fixtures", "check", "-h"],
        ["fixtures", "refresh", "-h"],
        ["fixtures", "freeze", "-h"],
        ["fixtures", "coverage", "-h"],
    ],
    ids=[
        "root",
        "convert",
        "inspect",
        "minify",
        "reformat",
        "extract-test-data",
        "extract-test-data-dp2",
        "verify-rewrite",
        "fuzz-masked-image",
        "schemas",
        "schemas-write",
        "schemas-check",
        "fixtures",
        "fixtures-check",
        "fixtures-refresh",
        "fixtures-freeze",
        "fixtures-coverage",
    ],
)
def test_short_help_alias(args: list[str]) -> None:
    """Test that -h is an alias for --help on the group and every
    subcommand.
    """
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "Usage:" in result.output


def test_schemas_write_package_option(tmp_path: Path) -> None:
    """Verify --package freezes only schemas defined under that package."""
    runner = CliRunner()
    result = runner.invoke(
        main, ["schemas", "write", "--dir", str(tmp_path), "--package", "lsst.images.cells"]
    )
    assert result.exit_code == 0, result.output
    names = sorted(p.name for p in tmp_path.rglob("*.json"))
    assert any(n.startswith("cell_coadd-") for n in names)
    assert not any(n.startswith("image-") for n in names)


def test_cli_describe_visit_image() -> None:
    """The describe command renders a deserialized VisitImage."""
    path = current_fixture_path(FIXTURE_DIR, "visit_image")
    result = CliRunner().invoke(main, ["describe", str(path)])
    assert result.exit_code == 0, result.output
    assert "VisitImage" in result.output


def test_cli_describe_coadd_provenance() -> None:
    """The describe command renders a deserialized CoaddProvenance.

    Provenance is describable in its own right, not only as part of a coadd,
    so the command must not fall back to the default object repr for it.
    """
    path = current_fixture_path(FIXTURE_DIR, "coadd_provenance")
    result = CliRunner().invoke(main, ["describe", str(path)])
    assert result.exit_code == 0, result.output
    assert "CoaddProvenance" in result.output
    assert "input images" in result.output


def test_fixtures_check_reports_a_clean_tree() -> None:
    """Verify 'fixtures check' exits zero on the committed tree."""
    runner = click.testing.CliRunner()
    result = runner.invoke(
        main,
        [
            "fixtures",
            "check",
            "--dir",
            str(Path(__file__).parent / "data" / "schemas"),
            "--schema-dir",
            str(Path(__file__).parent.parent / "schemas"),
            "--exempt",
            "psfex_psf",
        ],
    )
    assert result.exit_code == 0, result.output


def test_fixtures_coverage_reports_positions_for_a_composite() -> None:
    """Verify 'fixtures coverage --schema' reports a composite's positions.

    Asserted on structure rather than on any particular gap, so adding a model
    or widening a fixture cannot turn this into a failure.
    """
    result = click.testing.CliRunner().invoke(
        main, ["fixtures", "coverage", "--dir", str(FIXTURE_DIR), "--schema", "cell_coadd"]
    )
    assert result.exit_code == 0, result.output
    assert result.output.startswith("cell_coadd ")
    assert "holds  .psf [cell_psf]" in result.output


def test_fixtures_coverage_emits_parseable_json() -> None:
    """Verify 'fixtures coverage --format json' emits a JSON object."""
    result = click.testing.CliRunner().invoke(
        main,
        ["fixtures", "coverage", "--dir", str(FIXTURE_DIR), "--schema", "cell_coadd", "--format", "json"],
    )
    assert result.exit_code == 0, result.output
    parsed = json.loads(result.output)
    (entry,) = parsed.values()
    assert {"sources", "expressed", "absent", "positions"} == set(entry)
    assert any(position["path"] == ".psf" for position in entry["positions"])
