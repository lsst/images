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

import copy
import dataclasses
import json
import os
import pickle
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tadpl import YX, BoundsError, Box, Interval, MaskPlane
from tadpl.cells import CellGrid, CellGridBounds, CellIJ
from tadpl.describe import DescribeOptions, Report
from tadpl.fits import FitsCompressionOptions, FitsInputArchive
from tadpl.serialization import JsonRef, class_for_schema, parameterize_tree, read_archive
from tadpl.tests import (
    RoundtripFits,
    RoundtripJson,
    RoundtripNdf,
    RoundtripZarr,
    add_gradient_background,
    assert_images_equal,
    assert_masked_images_equal,
    assert_psfs_equal,
    assert_values_equal,
    check_bounds_contains_broadcasting,
    current_fixture_path,
)

from lsst.images import get_legacy_deep_coadd_mask_planes
from lsst.images.cells import (
    CellCoadd,
    CellField,
    CellPointSpreadFunctionSerializationModel,
    CoaddProvenance,
    PatchDefinition,
)
from lsst.images.tests import (
    DP2_COADD_DATA_ID,
    DP2_COADD_MISSING_CELL,
    assert_cell_coadds_equal,
    compare_cell_coadd_to_legacy,
    compare_masked_image_to_legacy,
    compare_psf_to_legacy,
    compare_sky_projection_to_legacy_wcs,
    reset_afw_mask_planes,  # noqa: F401
)

try:
    import h5py  # noqa: F401

    HAVE_H5PY = True
except ImportError:
    HAVE_H5PY = False

try:
    import zarr
    from tadpl.zarr._store import open_store_for_read

    HAVE_ZARR = True
except ImportError:
    HAVE_ZARR = False

try:
    import lsst.afw.image  # noqa: F401
    from lsst.cell_coadds import MultipleCellCoadd as LegacyMultipleCellCoadd

    HAVE_LEGACY = True
except ImportError:
    HAVE_LEGACY = False
    type LegacyMultipleCellCoadd = Any  # type: ignore[no-redef]

EXTERNAL_DATA_DIR = os.environ.get("TESTDATA_IMAGES_DIR", None)
FIXTURE_DIR = Path(__file__).parent / "data" / "schemas"

skip_no_h5py = pytest.mark.skipif(not HAVE_H5PY, reason="h5py is not installed")
skip_no_legacy = pytest.mark.skipif(not HAVE_LEGACY, reason="lsst.afw (etc) could not be imported.")
skip_no_zarr = pytest.mark.skipif(not HAVE_ZARR, reason="zarr is not installed")


@dataclasses.dataclass
class _LegacyTestData:
    """A struct holding test data loaded from EXTERNAL_DATA_DIR."""

    filename: str
    tract_bbox: Box
    legacy_cell_coadd: LegacyMultipleCellCoadd
    cell_coadd: CellCoadd
    plane_map: dict[str, MaskPlane] = dataclasses.field(default_factory=get_legacy_deep_coadd_mask_planes)

    def make_psf_points(self, bbox: Box | None = None) -> YX[np.ndarray]:
        """Create random PSF sample points within the given bbox."""
        if bbox is None:
            bbox = self.cell_coadd.bbox
        rng = np.random.default_rng(44)
        xc, yc = np.meshgrid(
            np.arange(
                bbox.x.start + self.cell_coadd.grid.cell_shape.x * 0.5,
                bbox.x.stop,
                self.cell_coadd.grid.cell_shape.x,
            ),
            np.arange(
                bbox.y.start + self.cell_coadd.grid.cell_shape.y * 0.5,
                bbox.y.stop,
                self.cell_coadd.grid.cell_shape.y,
            ),
        )
        return YX(
            y=yc.ravel() + rng.uniform(-0.4, 0.4, size=yc.size),
            x=xc.ravel() + rng.uniform(-0.4, 0.4, size=xc.size),
        )


@pytest.fixture
def legacy_test_data(reset_afw_mask_planes: None) -> _LegacyTestData:  # noqa: F811
    """Return a struct of CellCoadd loaded from legacy test data.

    Skips if ``TESTDATA_IMAGES_DIR`` is not set or if ``lsst.cell_coadds``
    cannot be imported.
    """
    if EXTERNAL_DATA_DIR is None:
        pytest.skip("TESTDATA_IMAGES_DIR is not in the environment.")
    try:
        from lsst.cell_coadds import MultipleCellCoadd
    except ImportError:
        pytest.skip("lsst.cell_coadds could not be imported.")
    filename = os.path.join(EXTERNAL_DATA_DIR, "dp2", "legacy", "deep_coadd_cell_predetection.fits")
    plane_map = get_legacy_deep_coadd_mask_planes()
    legacy_cell_coadd = MultipleCellCoadd.read_fits(filename)
    with open(os.path.join(EXTERNAL_DATA_DIR, "dp2", "legacy", "skyMap.pickle"), "rb") as stream:
        skymap = pickle.load(stream)
    cell_coadd = CellCoadd.from_legacy_cell_coadd(
        legacy_cell_coadd,
        plane_map=plane_map,
        tract_info=skymap[DP2_COADD_DATA_ID["tract"]],
    )
    return _LegacyTestData(
        filename=filename,
        tract_bbox=Box.from_legacy(skymap[DP2_COADD_DATA_ID["tract"]].getBBox()),
        legacy_cell_coadd=legacy_cell_coadd,
        cell_coadd=cell_coadd,
    )


@pytest.fixture
def minified_cell_coadd() -> CellCoadd:
    """Return a tiny CellCoadd from JSON data stored in this package."""
    path = current_fixture_path(FIXTURE_DIR, "cell_coadd", variant="dp2")
    return read_archive(path, CellCoadd)


def make_subbox(full_bbox: Box) -> Box:
    """Make a box that's useful for nontrivial subimage tests.

    This box only overlaps (but does not fully cover) the middle 2 (of 4)
    cells in y, while covering exactly the last column of cells in x. It does
    not cover the missing cell.
    """
    return Box.factory[
        full_bbox.y.start + 252 : full_bbox.y.stop - 175,
        full_bbox.x.stop - 150 : full_bbox.x.stop,
    ]


def test_cell_coadd_repr_str_pinned(minified_cell_coadd: CellCoadd) -> None:
    """Pin the exact str and repr output of a CellCoadd.

    A coadd takes component types no string can express, so repr is the
    descriptive form rather than a constructor call.  Both come from the
    report, as they do for the sibling `VisitImage`.
    """
    assert str(minified_cell_coadd) == "CellCoadd([y=48:60, x=36:48], tract=9813)"
    assert repr(minified_cell_coadd) == "<CellCoadd([y=48:60, x=36:48], tract=9813)>"


def report_fields(report: Report) -> dict[str, Any]:
    """Return a mapping from report field label to field value."""
    return {field.label: field.value for field in report.fields}


def make_test_provenance() -> CoaddProvenance:
    """Return a provenance with three input images taken over two nights,
    whose contributions cover three cells unevenly.
    """
    inputs = CoaddProvenance.make_empty_input_table(3)
    inputs["instrument"] = "LSSTCam"
    inputs["physical_filter"] = "r_57"
    inputs["visit"] = [101, 102, 103]
    inputs["detector"] = [1, 2, 3]
    inputs["day_obs"] = [20250520, 20250520, 20250521]
    contributions = CoaddProvenance.make_empty_contribution_table(6)
    contributions["cell_i"] = [0, 0, 0, 1, 1, 2]
    contributions["cell_j"] = 0
    return CoaddProvenance(inputs=inputs, contributions=contributions)


def test_coadd_provenance_repr_str_pinned(minified_cell_coadd: CellCoadd) -> None:
    """Pin the str and repr of a CoaddProvenance.

    Neither table can be expressed in an eval-able string, so repr is the
    descriptive form, and both report only what len() can answer.
    """
    provenance = minified_cell_coadd.provenance
    assert str(provenance) == "CoaddProvenance(6 input images)"
    assert repr(provenance) == "<CoaddProvenance(6 input images)>"


def test_coadd_provenance_brief_report_skips_column_scans(minified_cell_coadd: CellCoadd) -> None:
    """The brief report carries no fields, so repr and str never scan a
    column of either table.
    """
    report = minified_cell_coadd.provenance._describe(DescribeOptions(brief=True))
    assert not report.fields
    assert report.to_repr() == "<CoaddProvenance(6 input images)>"


def test_coadd_provenance_report_summarizes_its_tables(minified_cell_coadd: CellCoadd) -> None:
    """The expanded report summarizes both tables instead of rendering them."""
    report = minified_cell_coadd.provenance.describe()
    assert report.type_name == "CoaddProvenance"
    assert report_fields(report) == {
        "instrument": "LSSTCam",
        "physical_filter": "r_57",
        "input images": "6 from 6 visits",
        "day_obs": "20250520",
        "cells": "3 with contributions",
        "per cell": "6 input images",
    }
    assert list(report_fields(report)) == [
        "instrument",
        "physical_filter",
        "input images",
        "day_obs",
        "cells",
        "per cell",
    ]
    # Rich renders an astropy table as plain text and never consults its
    # _repr_html_, so the report tabulates nothing.
    assert not report.tables
    assert "input images" in report._repr_html_()


def test_coadd_provenance_report_counts_cells_against_bounds(minified_cell_coadd: CellCoadd) -> None:
    """Given the image's cells, the report states coverage as a fraction."""
    report = minified_cell_coadd.provenance._describe(bounds=minified_cell_coadd.bounds)
    assert report_fields(report)["cells"] == "3 of 3 with contributions"


def test_coadd_provenance_report_shows_partial_cell_coverage() -> None:
    """Cells with image data but no contribution rows show up in the ratio."""
    grid = CellGrid(bbox=Box.from_shape((30, 30)), cell_shape=YX(10, 10))
    bounds = CellGridBounds(grid=grid, bbox=Box.factory[0:30, 0:30])
    report = make_test_provenance()._describe(bounds=bounds)
    assert report_fields(report)["cells"] == "3 of 9 with contributions"


def test_coadd_provenance_report_ranges_over_nights_and_cells() -> None:
    """Several visits, several nights and uneven cell coverage give the
    ranged forms of each field.
    """
    fields = report_fields(make_test_provenance().describe())
    assert fields["input images"] == "3 from 3 visits"
    assert fields["day_obs"] == "20250520 - 20250521"
    assert fields["cells"] == "3 with contributions"
    assert fields["per cell"] == "1 - 3 input images (median 2)"


def test_empty_coadd_provenance_cannot_be_constructed() -> None:
    """Provenance is only meaningful when it records an input image."""
    with pytest.raises(ValueError, match="at least one input"):
        CoaddProvenance(
            inputs=CoaddProvenance.make_empty_input_table(0),
            contributions=CoaddProvenance.make_empty_contribution_table(0),
        )


def test_coadd_provenance_subset_without_contributions_is_none() -> None:
    """Subsetting to cells that no image contributed to yields no provenance
    rather than an empty one.
    """
    inputs = CoaddProvenance.make_empty_input_table(1)
    inputs["instrument"] = "LSSTCam"
    inputs["physical_filter"] = "r_57"
    inputs["visit"] = [101]
    inputs["detector"] = [1]
    inputs["day_obs"] = [20250520]
    contributions = CoaddProvenance.make_empty_contribution_table(1)
    contributions["cell_i"] = [0]
    contributions["cell_j"] = [0]
    contributions["instrument"] = "LSSTCam"
    contributions["visit"] = [101]
    contributions["detector"] = [1]
    provenance = CoaddProvenance(inputs=inputs, contributions=contributions)

    populated = provenance[CellIJ(0, 0)]
    assert populated is not None
    assert len(populated.inputs) == 1
    assert len(populated.contributions) == 1

    assert provenance[CellIJ(1, 1)] is None


def test_coadd_provenance_subset_inputs_are_unique() -> None:
    """Test that CoaddProvenance.subset doesn't generate duplicates from the
    same observation appearing in multiple cells.
    """
    inputs = CoaddProvenance.make_empty_input_table(2)
    inputs["instrument"] = "LSSTCam"
    inputs["physical_filter"] = "r_57"
    inputs["visit"] = [101, 102]
    inputs["detector"] = [1, 2]
    inputs["day_obs"] = [20250520, 20250520]
    contributions = CoaddProvenance.make_empty_contribution_table(4)
    contributions["instrument"] = "LSSTCam"
    # Each observation contributes to both cells.
    contributions["visit"] = [101, 102, 101, 102]
    contributions["detector"] = [1, 2, 1, 2]
    contributions["cell_i"] = 0
    contributions["cell_j"] = [0, 0, 1, 1]
    provenance = CoaddProvenance(inputs=inputs, contributions=contributions)

    subset = provenance.subset([CellIJ(0, 0), CellIJ(0, 1)])

    assert len(subset.contributions) == 4
    assert len(subset.inputs) == 2
    assert set(zip(subset.inputs["visit"], subset.inputs["detector"])) == {(101, 1), (102, 2)}


def test_coadd_provenance_report_counts_one_input_image_in_the_singular() -> None:
    """Pin the singular forms of the counted phrases.

    One input image is what the standalone ``coadd_provenance`` file holds,
    and what a single-cell subset of a coadd holds, so this is the case the
    ``describe`` command line subcommand shows most often.
    """
    inputs = CoaddProvenance.make_empty_input_table(1)
    inputs["instrument"] = "LSSTCam"
    inputs["physical_filter"] = "r_57"
    inputs["visit"] = [101]
    inputs["detector"] = [1]
    inputs["day_obs"] = [20250520]
    provenance = CoaddProvenance(
        inputs=inputs, contributions=CoaddProvenance.make_empty_contribution_table(1)
    )
    assert str(provenance) == "CoaddProvenance(1 input image)"
    assert repr(provenance) == "<CoaddProvenance(1 input image)>"
    fields = report_fields(provenance.describe())
    assert fields["input images"] == "1 from 1 visit"
    assert fields["per cell"] == "1 input image"


def test_cell_coadd_report_accounts_for_every_component(minified_cell_coadd: CellCoadd) -> None:
    """Nothing the coadd carries is absent from its report."""
    report = minified_cell_coadd.describe()
    fields = report_fields(report)
    assert fields["mask_fractions"] == "rejected"
    assert fields["noise_realizations"] == "1 image (dtype float32)"
    assert fields["aperture_corrections"] == "3 fields"
    # Provenance is a child, so it needs no field line of its own.
    assert "provenance" not in fields
    assert list(report.children) == [
        "image",
        "mask",
        "variance",
        "sky_projection",
        "psf",
        "provenance",
        "backgrounds",
    ]
    provenance = report.children["provenance"]
    assert provenance.type_name == "CoaddProvenance"
    # The coadd passed its cells down, so coverage is stated as a fraction.
    assert report_fields(provenance)["cells"] == "3 of 3 with contributions"


def test_cell_coadd_report_counts_aperture_corrections_only(minified_cell_coadd: CellCoadd) -> None:
    """A coadd can carry dozens of aperture corrections with long names, so
    the report counts them and never names them, detail or not.
    """
    plain = report_fields(minified_cell_coadd.describe())["aperture_corrections"]
    assert plain == "3 fields"
    detailed = report_fields(minified_cell_coadd.describe(detail=True))["aperture_corrections"]
    assert detailed == "3 fields"  # No additional detail


def test_cell_coadd_report_states_absent_provenance(minified_cell_coadd: CellCoadd) -> None:
    """A coadd with no provenance says so, while components that are merely
    empty stay out of the report.
    """
    bare = CellCoadd(
        minified_cell_coadd.image,
        mask=minified_cell_coadd.mask,
        variance=minified_cell_coadd.variance,
        sky_projection=minified_cell_coadd.sky_projection,
        band=minified_cell_coadd.band,
        psf=minified_cell_coadd.psf,
        patch=minified_cell_coadd.patch,
    )
    report = bare.describe()
    fields = report_fields(report)
    assert fields["provenance"] == "none"
    assert "provenance" not in report.children
    assert "mask_fractions" not in fields
    assert "noise_realizations" not in fields
    assert "aperture_corrections" not in fields


def test_cell_coadd_copy_preserves_absent_optional_state(minified_cell_coadd: CellCoadd) -> None:
    """Copying must support coadds without patch or provenance records."""
    minified_cell_coadd._patch = None
    minified_cell_coadd._provenance = None

    copied = minified_cell_coadd.copy()

    assert copied._patch is None
    assert copied._provenance is None
    assert_masked_images_equal(copied, minified_cell_coadd)
    with pytest.raises(AttributeError, match="no patch"):
        copied.patch
    with pytest.raises(AttributeError, match="no provenance"):
        copied.provenance


def test_cell_grid_patch_str_uses_clean_geometry() -> None:
    """CellGrid, PatchDefinition and CellGridBounds str drop the
    Interval/YX/Box/CellIJ wrappers.

    The report renders field values with str, so these must use the compact
    geometry forms rather than pydantic's default field-by-field repr.
    """
    grid = CellGrid(bbox=Box.from_shape((100, 200)), cell_shape=YX(10, 20))
    assert str(grid) == "[y=0:100, x=0:200], cell_shape=(y=10, x=20)"

    patch = PatchDefinition(id=73, index=YX(7, 3), inner_bbox=Box.factory[1:3, 2:4], cells=grid)
    assert str(patch) == (
        "id=73, index=(y=7, x=3), inner_bbox=[y=1:3, x=2:4], "
        "cells=([y=0:100, x=0:200], cell_shape=(y=10, x=20))"
    )
    # repr stays as the pydantic default so it remains eval-ish and distinct.
    assert "Interval(" in repr(patch)
    assert "YX(" in repr(patch)

    bounds = CellGridBounds(grid=grid, bbox=Box.factory[0:40, 0:60])
    assert str(bounds) == "[y=0:40, x=0:60] in grid ([y=0:100, x=0:200], cell_shape=(y=10, x=20))"
    bounds_missing = CellGridBounds(
        grid=grid, bbox=Box.factory[0:40, 0:60], missing=frozenset({CellIJ(i=1, j=1), CellIJ(i=0, j=2)})
    )
    assert str(bounds_missing) == (
        "[y=0:40, x=0:60] in grid ([y=0:100, x=0:200], cell_shape=(y=10, x=20)), "
        "missing={(i=0, j=2), (i=1, j=1)}"
    )
    assert "Interval(" in repr(bounds_missing)


def test_cell_shape_accepts_both_spellings() -> None:
    """Verify both on-disk spellings of an XY pair still validate.

    Shipped cell_coadd 1.0.0 files carry the array spelling, so this stays
    readable until a major bump retires the as_shipped fixture.  A focused
    check here gives a two-line failure instead of a 52 KB fixture failing
    to read.
    """
    tree_cls = class_for_schema("cell_psf")
    assert tree_cls is not None
    model = parameterize_tree(tree_cls, JsonRef)
    fixture = json.loads(current_fixture_path(FIXTURE_DIR, "cell_psf").read_text())
    assert fixture["bounds"]["grid"]["cell_shape"] == {"y": 4, "x": 4}

    legacy = copy.deepcopy(fixture)
    legacy["bounds"]["grid"]["cell_shape"] = [4, 4]
    tree = model.model_validate(legacy)
    assert isinstance(tree, CellPointSpreadFunctionSerializationModel)
    assert tree.bounds.grid.cell_shape.y == 4
    assert tree.bounds.grid.cell_shape.x == 4


def test_cell_psf_rejects_index_below_bounds(minified_cell_coadd: CellCoadd) -> None:
    """An index below the PSF bounds must not wrap around its array."""
    start = minified_cell_coadd.psf.bounds.subgrid_start
    with pytest.raises(BoundsError, match="out of bounds"):
        minified_cell_coadd.psf[CellIJ(i=start.i - 1, j=start.j)]


def test_from_legacy(legacy_test_data: _LegacyTestData) -> None:
    """Test constructing a CellCoadd by converting a legacy
    ``MultipleCellCoadd``.
    """
    assert legacy_test_data.cell_coadd.bounds.missing == {CellIJ(**DP2_COADD_MISSING_CELL)}
    assert legacy_test_data.cell_coadd.bbox == Box.factory[12900:13500, 9600:10050]
    compare_cell_coadd_to_legacy(
        legacy_test_data.cell_coadd,
        legacy_test_data.legacy_cell_coadd,
        tract_bbox=legacy_test_data.tract_bbox,
        plane_map=legacy_test_data.plane_map,
        psf_points=legacy_test_data.make_psf_points(),
    )


def test_roundtrip(legacy_test_data: _LegacyTestData) -> None:
    """Test that a CellCoadd roundtrips through FITS."""
    with RoundtripFits(legacy_test_data.cell_coadd, "CellCoadd") as roundtrip:
        # Check a subimage read (no component arg — does not trigger a skip).
        subbox = Box.factory[
            legacy_test_data.cell_coadd.bbox.y.start + 252 : legacy_test_data.cell_coadd.bbox.y.stop - 175,
            legacy_test_data.cell_coadd.bbox.x.stop - 150 : legacy_test_data.cell_coadd.bbox.x.stop,
        ]
        subimage = roundtrip.get(bbox=subbox)
        assert_masked_images_equal(subimage, legacy_test_data.cell_coadd[subbox], expect_view=False)
        # Make sure the images we read see themselves as owning their own data.
        assert subimage.image.array.flags.owndata
        assert subimage.image.array.flags.writeable
        with roundtrip.inspect() as fits:
            for extname in ["IMAGE", "MASK", "VARIANCE", "MASK_FRACTIONS/REJECTED"] + [
                f"NOISE_REALIZATIONS/{n}" for n in range(len(legacy_test_data.cell_coadd.noise_realizations))
            ]:
                assert fits[extname].header["ZTILE1"] == legacy_test_data.cell_coadd.grid.cell_shape.x
                assert fits[extname].header["ZTILE2"] == legacy_test_data.cell_coadd.grid.cell_shape.y
    # Fixture self-consistency: bbox and missing-cell set are as expected.
    assert legacy_test_data.cell_coadd.bounds.missing == {CellIJ(**DP2_COADD_MISSING_CELL)}
    assert legacy_test_data.cell_coadd.bbox == Box.factory[12900:13500, 9600:10050]
    # Full round-trip fidelity.
    assert_cell_coadds_equal(roundtrip.result, legacy_test_data.cell_coadd, expect_view=False)
    compare_cell_coadd_to_legacy(
        roundtrip.result,
        legacy_test_data.legacy_cell_coadd,
        tract_bbox=legacy_test_data.tract_bbox,
        plane_map=legacy_test_data.plane_map,
        psf_points=legacy_test_data.make_psf_points(),
    )


def test_roundtrip_components(legacy_test_data: _LegacyTestData) -> None:
    """Test component and subimage reads.

    This test will be skipped if `lsst.daf.butler` is not available instead of
    falling back to non-butler I/O, which is why we don't want to merge it
    with `test_roundtrip`.
    """
    with RoundtripFits(legacy_test_data.cell_coadd, "CellCoadd") as roundtrip:
        subbox = make_subbox(legacy_test_data.cell_coadd.bbox)
        subpsf = roundtrip.get("psf", bbox=subbox)
        assert subpsf.bounds.bbox == Box(
            y=Interval.factory[
                legacy_test_data.cell_coadd.bbox.y.start + 150 : legacy_test_data.cell_coadd.bbox.y.stop - 150
            ],
            x=subbox.x,
        )
        assert_psfs_equal(
            subpsf,
            legacy_test_data.cell_coadd.psf,
            points=legacy_test_data.make_psf_points(subbox),
        )
        assert roundtrip.get("bbox") == legacy_test_data.cell_coadd.bbox
        alternates = {
            k: roundtrip.get(k)
            for k in [
                "sky_projection",
                "image",
                "mask",
                "variance",
                "masked_image",
                "psf",
                "aperture_corrections",
                "provenance",
                "backgrounds",
                "bbox",
                "unit",
            ]
        }
        # Read all the components at once.
        all_components = roundtrip.get("components")
        assert set(all_components) == set(alternates) - {"masked_image"}
        assert all_components["bbox"] == alternates["bbox"]
        assert all_components["unit"] == legacy_test_data.cell_coadd.unit
        assert_psfs_equal(all_components["psf"], alternates["psf"])
        assert_images_equal(all_components["image"], alternates["image"])

        backgrounds = roundtrip.get("backgrounds")
        assert backgrounds.keys() == set()
        assert backgrounds.subtracted is None

        compare_cell_coadd_to_legacy(
            roundtrip.result,
            legacy_test_data.legacy_cell_coadd,
            tract_bbox=legacy_test_data.tract_bbox,
            plane_map=legacy_test_data.plane_map,
            alternates=alternates,
            psf_points=legacy_test_data.make_psf_points(),
        )


def test_fits_compression(legacy_test_data: _LegacyTestData) -> None:
    """Test lossy FITS compression produces the expected headers."""
    with RoundtripFits(
        legacy_test_data.cell_coadd,
        storage_class="CellCoadd",
        recipe="lossy16",
        compression_options={
            "image": FitsCompressionOptions.LOSSY,
            "variance": FitsCompressionOptions.LOSSY,
        },
    ) as roundtrip:
        with roundtrip.inspect() as fits:
            for extname in ["IMAGE", "MASK", "VARIANCE", "MASK_FRACTIONS/REJECTED"] + [
                f"NOISE_REALIZATIONS/{n}" for n in range(len(legacy_test_data.cell_coadd.noise_realizations))
            ]:
                assert fits[extname].header["ZTILE1"] == legacy_test_data.cell_coadd.grid.cell_shape.x
                assert fits[extname].header["ZTILE2"] == legacy_test_data.cell_coadd.grid.cell_shape.y
                if extname == "MASK" or extname.startswith("MASK_FRACTIONS"):
                    assert fits[extname].header["ZCMPTYPE"] == "GZIP_2"
                else:
                    assert fits[extname].header["ZCMPTYPE"] == "RICE_1"
                    assert fits[extname].header["ZQUANTIZ"] == "SUBTRACTIVE_DITHER_2"


@pytest.mark.parametrize("psf_tile_shape", [None, (1, 1, 5, 5)])
def test_multithreaded_read_reads_extra_planes_with_masked_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    minified_cell_coadd: CellCoadd,
    psf_tile_shape: tuple[int, ...] | None,
) -> None:
    """Verify that a multithreaded read of a FITS file reads a CellCoadd's
    mask fractions and noise realizations at the same time as its image, mask
    and variance, and reads its PSF in a thread too only when the PSF is
    compressed in tiles large enough to be worth one; otherwise the PSF is
    read in the calling thread after the others.
    """
    # The fixture's planes are compressed in tiles of one 6x6 cell, and its
    # PSF by default in rows of 5 pixels.  These thresholds make the planes
    # and a PSF in 5x5 tiles, but not one in rows, worth a thread.
    monkeypatch.setattr("tadpl.fits._input_archive._MIN_THREADED_TILE_SIZE", 25)
    monkeypatch.setattr("tadpl.fits._input_archive._MIN_TWO_THREAD_TILE_SIZE", 25)
    path = tmp_path / "coadd.fits"
    compression_options = (
        {} if psf_tile_shape is None else {"psf": FitsCompressionOptions(tile_shape=psf_tile_shape)}
    )
    minified_cell_coadd.write(str(path), compression_options=compression_options)

    # The image, mask, variance, mask fraction and noise realization are five
    # arrays, which is as many as are ever read at once, so a PSF read in a
    # thread waits for one of them to finish.
    reads_at_once = 5
    lock = threading.Lock()
    all_started = threading.Event()
    in_progress = 0
    most_in_progress = 0
    psf_read: tuple[int, int] | None = None
    """The thread that read the PSF, and how many other reads were then in
    progress.
    """
    get_array = FitsInputArchive.get_array

    def tracked_get_array(archive: FitsInputArchive, model: Any, **kwargs: Any) -> np.ndarray:
        nonlocal in_progress, most_in_progress, psf_read
        with lock:
            if model.source == "fits:PSF":
                psf_read = (threading.get_ident(), in_progress)
            in_progress += 1
            most_in_progress = max(most_in_progress, in_progress)
            if in_progress == reads_at_once:
                all_started.set()
        try:
            # Hold each read back, for a limited time, so that reads made in
            # different threads are certain to overlap.
            all_started.wait(timeout=5)
            return get_array(archive, model, **kwargs)
        finally:
            with lock:
                in_progress -= 1

    monkeypatch.setattr(FitsInputArchive, "get_array", tracked_get_array)
    result = CellCoadd.read(path, multithreaded=True)
    assert most_in_progress == reads_at_once
    if psf_tile_shape is None:
        assert psf_read == (threading.get_ident(), 0)
    else:
        assert psf_read is not None
        assert psf_read[0] != threading.get_ident()
    # Compare the arrays that were read directly: assert_cell_coadds_equal
    # also evaluates the PSFs, which needs lsst.afw.
    assert_masked_images_equal(result, minified_cell_coadd, expect_view=False)
    assert result.mask_fractions.keys() == minified_cell_coadd.mask_fractions.keys()
    for name, written in minified_cell_coadd.mask_fractions.items():
        assert_images_equal(result.mask_fractions[name], written, expect_view=False)
    for read, written in zip(result.noise_realizations, minified_cell_coadd.noise_realizations, strict=True):
        assert_images_equal(read, written, expect_view=False)
    np.testing.assert_array_equal(result.psf._array, minified_cell_coadd.psf._array)


@skip_no_zarr
def test_zarr_roundtrip_uses_cell_aligned_chunks(legacy_test_data: _LegacyTestData) -> None:
    """Verify writing a CellCoadd to zarr aligns chunks to the cell shape.

    The bug fixed in DM-55041 was that ``write()`` probed
    ``obj.cell_shape`` / ``obj.cell_grid`` but `CellCoadd` exposes
    the cell shape under ``obj.grid.cell_shape``. Without the fix,
    real CellCoadd writes fall back to generic 256-pixel chunks
    instead of cell-aligned chunks.
    """
    cell_shape = legacy_test_data.cell_coadd.grid.cell_shape
    with RoundtripZarr(legacy_test_data.cell_coadd, "CellCoadd") as roundtrip:
        with open_store_for_read(roundtrip.filename) as store:
            root = zarr.open_group(store=store, mode="r", zarr_format=3)
            assert tuple(root["image"].chunks) == (cell_shape.y, cell_shape.x)


@skip_no_zarr
def test_fits_zarr_consistency(legacy_test_data: _LegacyTestData) -> None:
    """Verify FITS and zarr backends produce equal CellCoadds on
    round-trip.
    """
    with (
        RoundtripFits(legacy_test_data.cell_coadd) as fits_rt,
        RoundtripZarr(legacy_test_data.cell_coadd) as zarr_rt,
    ):
        assert_cell_coadds_equal(legacy_test_data.cell_coadd, fits_rt.result, expect_view=False)
        assert_cell_coadds_equal(legacy_test_data.cell_coadd, zarr_rt.result, expect_view=False)
        assert_cell_coadds_equal(fits_rt.result, zarr_rt.result, expect_view=False)


def test_json_roundtrip(legacy_test_data: _LegacyTestData) -> None:
    """Verify a CellCoadd round-trips correctly through the JSON archive."""
    with RoundtripJson(legacy_test_data.cell_coadd) as roundtrip:
        pass
    assert_cell_coadds_equal(roundtrip.result, legacy_test_data.cell_coadd, expect_view=False)


def test_to_legacy_cell_coadd(legacy_test_data: _LegacyTestData) -> None:
    """Verify converting a CellCoadd back into a legacy MultipleCellCoadd."""
    legacy_cell_coadd = legacy_test_data.cell_coadd.to_legacy_cell_coadd()
    compare_cell_coadd_to_legacy(
        legacy_test_data.cell_coadd,
        legacy_cell_coadd,
        tract_bbox=legacy_test_data.tract_bbox,
        plane_map=legacy_test_data.plane_map,
        psf_points=legacy_test_data.make_psf_points(),
    )
    with pytest.raises(ValueError, match="MultipleCellCoadd requires"):
        legacy_test_data.cell_coadd[make_subbox(legacy_test_data.cell_coadd.bbox)].to_legacy_cell_coadd()


def make_coadd_missing_last_column(coadd: CellCoadd) -> CellCoadd:
    """Return a copy of a coadd whose last column of cells is missing."""
    last_column = max(cell.j for cell in coadd.bounds.cell_indices())
    survivors = [cell for cell in coadd.bounds.cell_indices() if cell.j < last_column]
    cell_boxes = [coadd.grid.bbox_of(cell) for cell in survivors]
    result_bbox = Box(
        Interval(min(b.y.start for b in cell_boxes), max(b.y.stop for b in cell_boxes)),
        Interval(min(b.x.start for b in cell_boxes), max(b.x.stop for b in cell_boxes)),
    )
    result_bounds = CellGridBounds(
        grid=coadd.grid, bbox=result_bbox, missing=coadd.bounds[result_bbox].missing
    )
    tmp = coadd.copy()
    holes = Box(coadd.bbox.y, Interval(coadd.bbox.x.stop - coadd.grid.cell_shape.x, coadd.bbox.x.stop))
    where = holes.slice_within(coadd.bbox)
    tmp.image.array[where.y, where.x] = 0.0
    tmp.variance.array[where.y, where.x] = np.inf
    column = np.zeros(tmp.mask.array.shape[:2], dtype=bool)
    column[where.y, where.x] = True
    tmp.mask.clear(None, column)
    tmp.mask.set("NO_DATA", column)
    for fraction in tmp.mask_fractions.values():
        fraction.array[where.y, where.x] = 0.0
    for noise in tmp.noise_realizations:
        noise.array[where.y, where.x] = 0.0

    def adjust_ap_corr(field: CellField | None) -> CellField | None:
        if field is None:
            return None
        bounds: CellGridBounds = result_bounds.intersection(field.bounds)
        array = np.full(bounds.subgrid_size.as_tuple(), np.nan, dtype=float)
        for cell_index in bounds.cell_indices():
            array[cell_index.within_subgrid_array(bounds)] = field.value_in_cell(cell_index)
        return CellField(bounds, array, unit=field.unit)

    result = CellCoadd(
        tmp.image,
        mask=tmp.mask,
        variance=tmp.variance,
        mask_fractions=tmp.mask_fractions,
        noise_realizations=tmp.noise_realizations,
        band=tmp.band,
        psf=coadd.psf[result_bbox],
        aperture_corrections={
            name: adjust_ap_corr(field) for name, field in coadd.aperture_corrections.items()
        },
        patch=tmp.patch,
        provenance=coadd.provenance.subset(survivors),
        backgrounds=tmp.backgrounds,
    )
    assert result_bounds == result.bounds
    return result


@skip_no_legacy
def test_to_legacy_cell_coadd_missing_last_column(minified_cell_coadd: CellCoadd) -> None:
    """Verify converting a coadd whose cells stop short of its bounding box.

    Legacy ``MultipleCellCoadd`` accepts an ``inner_bbox`` that spans cells it
    does not have, so a bounding box that is aligned with the cell grid while
    its outermost cells are missing is convertible.
    """
    coadd = make_coadd_missing_last_column(minified_cell_coadd)
    assert coadd.bbox != coadd.bounds.bbox
    legacy_cell_coadd = coadd.to_legacy_cell_coadd()
    assert Box.from_legacy(legacy_cell_coadd.inner_bbox) == coadd.bbox
    assert set(legacy_cell_coadd.cells.keys()) == {cell.to_legacy() for cell in coadd.bounds.cell_indices()}
    compare_cell_coadd_to_legacy(
        coadd,
        legacy_cell_coadd,
        tract_bbox=coadd.sky_projection.pixel_frame.bbox,
    )


@skip_no_legacy
def test_to_legacy(legacy_test_data: _LegacyTestData) -> None:
    """Test converting a CellCoadd back into a legacy Exposure."""
    legacy_exposure = legacy_test_data.cell_coadd.to_legacy()
    assert legacy_exposure.getFilter().bandLabel == legacy_test_data.cell_coadd.band
    assert Box.from_legacy(legacy_exposure.getBBox()) == legacy_test_data.cell_coadd.bbox
    compare_masked_image_to_legacy(
        legacy_test_data.cell_coadd,
        legacy_exposure.maskedImage,
        plane_map=legacy_test_data.plane_map,
        expect_view=True,
    )
    compare_psf_to_legacy(
        legacy_test_data.cell_coadd.psf,
        legacy_exposure.getPsf(),
        points=legacy_test_data.make_psf_points(),
        expect_legacy_raise_on_out_of_bounds=True,
    )
    compare_sky_projection_to_legacy_wcs(
        legacy_test_data.cell_coadd.sky_projection,
        legacy_exposure.getWcs(),
        legacy_test_data.cell_coadd.sky_projection.pixel_frame,
        subimage_bbox=legacy_test_data.cell_coadd.bbox,
        is_fits=True,
    )
    subbox = make_subbox(legacy_test_data.cell_coadd.bbox)
    compare_masked_image_to_legacy(
        legacy_test_data.cell_coadd[subbox],
        legacy_test_data.cell_coadd[subbox].to_legacy().maskedImage,
        plane_map=legacy_test_data.plane_map,
        expect_view=True,
    )


@skip_no_h5py
def test_ndf_roundtrip(legacy_test_data: _LegacyTestData) -> None:
    """Test that CellCoadd round-trips through NDF."""
    with RoundtripNdf(legacy_test_data.cell_coadd, "CellCoadd") as roundtrip:
        assert_cell_coadds_equal(roundtrip.result, legacy_test_data.cell_coadd, expect_view=False)


def test_apply_background_subimage(minified_cell_coadd: CellCoadd) -> None:
    """Test that applying a background to a subimage subtracts only the
    portion of the background model that overlaps the subimage.
    """
    field = add_gradient_background(
        minified_cell_coadd.backgrounds, minified_cell_coadd.unit, minified_cell_coadd.bbox
    )
    # Trim a different number of pixels from each side so a background rendered
    # over the wrong box cannot match by chance.
    subbox = Box.factory[
        minified_cell_coadd.bbox.y.start + 2 : minified_cell_coadd.bbox.y.stop - 3,
        minified_cell_coadd.bbox.x.start + 1 : minified_cell_coadd.bbox.x.stop - 2,
    ]
    subimage = minified_cell_coadd[subbox]
    original = subimage.image.array.copy()
    parent_pixels = minified_cell_coadd.image.copy()
    parent_subtracted = minified_cell_coadd.backgrounds.subtracted
    subimage.apply_background("gradient")
    assert subimage.backgrounds.subtracted is not None
    assert subimage.backgrounds.subtracted.name == "gradient"
    assert subimage.image.bbox == subbox
    expected = field.render(subbox, dtype=subimage.image.array.dtype).array
    assert_values_equal(original - subimage.image.array, expected, atol=1e-5)
    # Subtracting from a view must not write through to the parent's pixels or
    # flip the parent's subtracted background.
    assert not np.may_share_memory(parent_pixels, subimage.image.array)
    assert_images_equal(minified_cell_coadd.image, parent_pixels)
    assert minified_cell_coadd.backgrounds.subtracted is parent_subtracted


def test_apply_background_strong_exception_safety(
    minified_cell_coadd: CellCoadd,
) -> None:
    """Test that failing to apply a background leaves the image unmodified."""
    add_gradient_background(
        minified_cell_coadd.backgrounds, minified_cell_coadd.unit, minified_cell_coadd.bbox
    )
    minified_cell_coadd.apply_background("gradient")
    before = minified_cell_coadd.image.copy()
    with pytest.raises(KeyError):
        minified_cell_coadd.apply_background("missing")
    assert_images_equal(minified_cell_coadd.image, before)
    assert minified_cell_coadd.backgrounds.subtracted is not None
    assert minified_cell_coadd.backgrounds.subtracted.name == "gradient"


def test_apply_background_none_without_subtracted_background(minified_cell_coadd: CellCoadd) -> None:
    """Test that apply_background does nothing when the current and target
    background are both None.
    """
    assert minified_cell_coadd.backgrounds.subtracted is None
    before = minified_cell_coadd.image.copy()
    minified_cell_coadd.apply_background(None)
    assert_images_equal(minified_cell_coadd.image, before)
    assert minified_cell_coadd.backgrounds.subtracted is None


def test_cell_grid_bounds_contains_broadcasting(minified_cell_coadd: CellCoadd) -> None:
    """Test that CellGridBounds.contains broadcasts like a numpy ufunc."""
    assert minified_cell_coadd.bounds.missing, "fixture should retain a missing cell"
    check_bounds_contains_broadcasting(minified_cell_coadd.bounds)


def test_intersection_bounds_contains_broadcasting(minified_cell_coadd: CellCoadd) -> None:
    """Test that IntersectionBounds.contains broadcasts like a numpy ufunc."""
    # Clip the CellGridBounds with a Box offset by 1 pixel on each side so it
    # does not snap to any cell boundary, forcing a lazy IntersectionBounds.
    bounds = minified_cell_coadd.bounds
    clip = Box.factory[
        bounds.bbox.y.start + 1 : bounds.bbox.y.stop - 1,
        bounds.bbox.x.start + 1 : bounds.bbox.x.stop - 1,
    ]
    check_bounds_contains_broadcasting(bounds.intersection(clip))
