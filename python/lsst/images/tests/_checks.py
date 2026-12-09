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

__all__ = (
    "assert_cell_coadds_equal",
    "assert_visit_images_equal",
    "compare_amplifier_to_legacy",
    "compare_aperture_corrections_to_legacy",
    "compare_cell_coadd_provenance_to_legacy_lazy",
    "compare_cell_coadd_to_legacy",
    "compare_cell_coadd_to_legacy_lazy",
    "compare_detector_to_legacy",
    "compare_observation_summary_stats_to_legacy",
    "compare_visit_image_to_legacy",
)

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import astropy.time
import astropy.units as u
import astropy.wcs.wcsapi
import numpy as np
from tadpl import (
    XY,
    YX,
    Box,
    DetectorFrame,
    MaskPlane,
    TractFrame,
    get_legacy_non_cell_coadd_mask_planes,
    get_legacy_visit_image_mask_planes,
)
from tadpl.cells import CellGridBounds, CellIJ
from tadpl.fields import BaseField
from tadpl.tests import (
    annotate_errors,
    arrays_to_legacy_points,
    assert_masked_images_equal,
    assert_psfs_equal,
    assert_values_equal,
    cell_center_points,
    check_transform,
    compare_field_to_legacy,
    compare_image_to_legacy,
    compare_mask_to_legacy,
    compare_masked_image_to_legacy,
    compare_photo_calib_to_legacy,
    compare_psf_to_legacy,
    compare_sky_projection_to_legacy_wcs,
    legacy_points_to_xy_array,
)

from .._observation_summary_stats import ObservationSummaryStats
from .._visit_image import VisitImage
from ..cameras import Amplifier, Detector, DetectorType, ReadoutCorner
from ..cells import CellCoadd, CoaddProvenance

if TYPE_CHECKING:
    try:
        from lsst.cell_coadds import MultipleCellCoadd
    except ImportError:
        type MultipleCellCoadd = Any  # type: ignore[no-redef]
    try:
        from lsst.afw.image import PhotoCalib as LegacyPhotoCalib
    except ImportError:
        type LegacyPhotoCalib = Any  # type: ignore[no-redef]

# The sky-to-pixel direction of a SkyProjection is a numerical AST inversion
# of the celestial projection, so it carries a small error floor (~1e-9 px).
# A relative-only tolerance collapses to exact equality at pixel coordinate
# zero, so comparisons that can include the origin need a small absolute pixel
# tolerance to avoid reporting that numerical noise as a difference.
_AST_INV_ATOL = 1e-7


def assert_visit_images_equal(
    a: VisitImage,
    b: VisitImage,
    *,
    expect_view: bool | None = None,
) -> None:
    """Assert that two `.VisitImage` instances carry the same persistent state.

    Extends `~tadpl.tests.assert_masked_images_equal` with the
    VisitImage-specific attributes (PSF, filter, observation info, detector,
    aperture corrections, photometric scaling, backgrounds, polygon bounds,
    summary stats) so a round-trip check on a `.VisitImage` does not silently
    miss differences in any of them.

    Parameters
    ----------
    a
        First visit image to compare.
    b
        Second visit image to compare.
    expect_view
        If not `None`, also assert whether ``b`` shares memory with ``a``
        (i.e. is a view).
    """
    assert_masked_images_equal(a, b, expect_view=expect_view)
    assert a.summary_stats == b.summary_stats
    assert a.physical_filter == b.physical_filter
    assert a.band == b.band
    assert a.obs_info == b.obs_info
    assert a.detector == b.detector
    assert dict(a.aperture_corrections) == dict(b.aperture_corrections)
    assert a.photometric_scaling == b.photometric_scaling
    assert dict(a.backgrounds) == dict(b.backgrounds)
    assert a.backgrounds.subtracted == b.backgrounds.subtracted
    assert a.bounds == b.bounds
    assert_psfs_equal(a.psf, b.psf)


def assert_cell_coadds_equal(
    a: CellCoadd,
    b: CellCoadd,
    *,
    expect_view: bool | None = None,
) -> None:
    """Assert that two `.CellCoadd` instances carry the same persistent state.

    Extends the masked-image-style equality check with the
    CellCoadd-specific attributes (PSF, cell grid, missing cells, aperture
    corrections, backgrounds, patch/tract, band) so a round-trip check does not
    silently miss differences in any of them.

    Parameters
    ----------
    a
        First cell coadd to compare.
    b
        Second cell coadd to compare.
    expect_view
        If not `None`, also assert whether ``b`` shares memory with ``a``
        (i.e. is a view).
    """
    assert_masked_images_equal(a, b, expect_view=expect_view)
    assert a.band == b.band
    assert a.patch == b.patch
    assert a.tract == b.tract
    assert a.grid == b.grid
    assert a.bounds.missing == b.bounds.missing
    assert dict(a.backgrounds) == dict(b.backgrounds)
    assert a.backgrounds.subtracted == b.backgrounds.subtracted
    assert a.aperture_corrections.keys() == b.aperture_corrections.keys()
    for name, field in a.aperture_corrections.items():
        other_field = b.aperture_corrections[name]
        assert (field is None) == (other_field is None), f"Aperture correction {name} is None in only one"
        if field is not None and other_field is not None:
            assert field.bounds == other_field.bounds, f"Bounds differ for aperture correction {name}"
            assert_values_equal(field._array, other_field._array, label=f"aperture_corrections/{name}")
    assert_psfs_equal(a.psf, b.psf)


def compare_visit_image_to_legacy(
    visit_image: VisitImage,
    legacy_exposure: Any,
    *,
    plane_map: Mapping[str, MaskPlane] | None = None,
    expect_view: bool | None = None,
    instrument: str,
    visit: int,
    detector: int,
    applied_legacy_photo_calib: LegacyPhotoCalib | None = None,
    alternates: Mapping[str, Any] | None = None,
    check_photometric_scaling: bool = True,
) -> None:
    """Compare a `.VisitImage` object to a legacy `lsst.afw.image.Exposure`
    object.

    Parameters
    ----------
    visit_image
        New image to test.
    legacy_exposure
        Legacy image to test against.
    plane_map
        Mapping between new and legacy mask planes; defaults to the planes
        used by the legacy (`lsst.afw.image.Exposure`) visit image.
    expect_view
        Whether to test that the image and variance arrays do or do not share
        memory.
    instrument
        Expected instrument name.
    visit
        Expected visit ID.
    detector
        Expected detector ID.
    applied_legacy_photo_calib
        Legacy `lsst.afw.image.PhotoCalib` already applied to
        ``legacy_exposure``, used when comparing photometric scaling.
    alternates
        A mapping of other versions of one or more (new) components to also
        check against the legacy versions of those components.
    check_photometric_scaling
        If `False`, skip the photometric-scaling comparison.
    """
    if plane_map is None:
        plane_map = get_legacy_visit_image_mask_planes()
    compare_masked_image_to_legacy(
        visit_image,
        legacy_exposure.getMaskedImage(),
        plane_map=plane_map,
        expect_view=expect_view,
        alternates=alternates,
    )
    detector_bbox = Box.from_legacy(legacy_exposure.getDetector().getBBox())
    with annotate_errors("sky_projection"):
        compare_sky_projection_to_legacy_wcs(
            visit_image.sky_projection,
            legacy_exposure.getWcs(),
            DetectorFrame(instrument=instrument, visit=visit, detector=detector, bbox=detector_bbox),
            visit_image.bbox,
        )
    assert visit_image.sky_projection is visit_image.mask.sky_projection
    assert visit_image.sky_projection is visit_image.variance.sky_projection
    with annotate_errors("psf"):
        compare_psf_to_legacy(visit_image.psf, legacy_exposure.getPsf())
    with annotate_errors("summary_stats"):
        compare_observation_summary_stats_to_legacy(
            visit_image.summary_stats, legacy_exposure.info.getSummaryStats()
        )
    with annotate_errors("detector"):
        compare_detector_to_legacy(visit_image.detector, legacy_exposure.getDetector(), is_raw_assembled=True)
    # Make a tiny box for Field comparisons that need to make arrays; that can
    # get expensive otherwise.
    tiny_bbox = detector_bbox.local[2:4, 3:6]
    with annotate_errors("aperture_corrections"):
        compare_aperture_corrections_to_legacy(
            visit_image.aperture_corrections, legacy_exposure.info.getApCorrMap(), tiny_bbox
        )
    if check_photometric_scaling:
        with annotate_errors("photometric_scaling"):
            compare_photo_calib_to_legacy(
                visit_image.photometric_scaling,
                legacy_exposure.info.getPhotoCalib(),
                applied_legacy_photo_calib=applied_legacy_photo_calib,
                subimage_bbox=tiny_bbox,
            )
    if alternates:
        if (bbox := alternates.get("bbox")) is not None:
            assert bbox == visit_image.bbox
        if sky_projection := alternates.get("sky_projection"):
            with annotate_errors("sky_projection"):
                compare_sky_projection_to_legacy_wcs(
                    sky_projection,
                    legacy_exposure.getWcs(),
                    DetectorFrame(instrument=instrument, visit=visit, detector=detector, bbox=detector_bbox),
                    visit_image.bbox,
                )
        if psf := alternates.get("psf"):
            with annotate_errors("psf"):
                compare_psf_to_legacy(psf, legacy_exposure.getPsf())
        if summary_stats := alternates.get("summary_stats"):
            with annotate_errors("summary_stats"):
                compare_observation_summary_stats_to_legacy(
                    summary_stats, legacy_exposure.info.getSummaryStats()
                )
        if detector_obj := alternates.get("detector"):
            with annotate_errors("detector"):
                compare_detector_to_legacy(detector_obj, legacy_exposure.getDetector(), is_raw_assembled=True)
        if obs_info := alternates.get("obs_info"):
            visitInfo = legacy_exposure.visitInfo
            assert obs_info.instrument == visitInfo.getInstrumentLabel()
        if aperture_corrections := alternates.get("aperture_corrections"):
            with annotate_errors("aperture_corrections"):
                compare_aperture_corrections_to_legacy(
                    aperture_corrections, legacy_exposure.info.getApCorrMap(), tiny_bbox
                )
        if check_photometric_scaling:
            if (photometric_scaling := alternates.get("photometric_scaling", ...)) is not ...:
                with annotate_errors("photometric_scaling"):
                    compare_photo_calib_to_legacy(
                        photometric_scaling,
                        legacy_exposure.info.getPhotoCalib(),
                        applied_legacy_photo_calib=applied_legacy_photo_calib,
                        subimage_bbox=tiny_bbox,
                    )


def _check_cell_coadd_geometry(cell_coadd: CellCoadd, tract_bbox: Box) -> None:
    """Check the geometric self-consistency of a cell coadd's patch,
    bounds, grid, and bounding box.

    Parameters
    ----------
    cell_coadd
        Coadd to test.
    tract_bbox
        Bounding box of the full tract.
    """
    assert tract_bbox.contains(cell_coadd.patch.outer_bbox)
    assert cell_coadd.patch.outer_bbox.contains(cell_coadd.patch.inner_bbox)
    assert cell_coadd.patch.outer_bbox.contains(cell_coadd.bbox)
    # bounds.bbox is snapped to cell boundaries while cell_coadd.bbox is not,
    # but bounds.bbox can also shrink if one or more rows or columns of cells
    # are missing around the outside.  So the only guaranteed relationship is
    # that they overlap (i.e. intersection does not raise).
    cell_coadd.bounds.bbox.intersection(cell_coadd.bbox)
    assert cell_coadd.grid.bbox.contains(cell_coadd.bbox)


def compare_cell_coadd_to_legacy(
    cell_coadd: CellCoadd,
    legacy_cell_coadd: MultipleCellCoadd,
    *,
    tract_bbox: Box,
    plane_map: Mapping[str, MaskPlane] | None = None,
    alternates: Mapping[str, Any] | None = None,
    psf_points: XY[np.ndarray] | YX[np.ndarray] | None = None,
) -> None:
    """Compare a `.cells.CellCoadd` object to a legacy
    `lsst.cell_coadds.MultipleCellCoadd` object.

    Parameters
    ----------
    cell_coadd
        New coadd to test.
    legacy_cell_coadd
        Legacy coadd to test against.
    tract_bbox
        Bounding box of the full tract.
    plane_map
        Mapping between new and legacy mask planes.
    alternates
        A mapping of other versions of one or more (new) components to also
        check against the legacy versions of those components.
    psf_points
        Points to use to compare the PSFs.
    """
    legacy_stitched = legacy_cell_coadd.stitch(cell_coadd.bbox.to_legacy())
    compare_image_to_legacy(cell_coadd.image, legacy_stitched.image, expect_view=False)
    compare_mask_to_legacy(cell_coadd.mask, legacy_stitched.mask, plane_map=plane_map)
    compare_image_to_legacy(cell_coadd.variance, legacy_stitched.variance, expect_view=False)
    if legacy_stitched.mask_fractions is not None:
        compare_image_to_legacy(
            cell_coadd.mask_fractions["rejected"], legacy_stitched.mask_fractions, expect_view=False
        )
    for n in range(legacy_stitched.n_noise_realizations):
        compare_image_to_legacy(
            cell_coadd.noise_realizations[n], legacy_stitched.noise_realizations[n], expect_view=False
        )
    assert cell_coadd.skymap == legacy_stitched.identifiers.skymap
    assert cell_coadd.tract == legacy_stitched.identifiers.tract
    assert cell_coadd.patch.index.x == legacy_stitched.identifiers.patch.x
    assert cell_coadd.patch.index.y == legacy_stitched.identifiers.patch.y
    assert cell_coadd.band == legacy_stitched.identifiers.band
    _check_cell_coadd_geometry(cell_coadd, tract_bbox)
    assert cell_coadd.unit == u.Unit(legacy_cell_coadd.common.units.value)
    compare_sky_projection_to_legacy_wcs(
        cell_coadd.sky_projection,
        legacy_cell_coadd.wcs,
        TractFrame(
            skymap=legacy_cell_coadd.identifiers.skymap,
            tract=legacy_cell_coadd.identifiers.tract,
            bbox=tract_bbox,
        ),
        cell_coadd.bbox,
        is_fits=True,
    )
    assert cell_coadd.sky_projection is cell_coadd.mask.sky_projection
    assert cell_coadd.sky_projection is cell_coadd.variance.sky_projection
    compare_psf_to_legacy(
        cell_coadd.psf, legacy_stitched.psf, expect_legacy_raise_on_out_of_bounds=True, points=psf_points
    )
    compare_aperture_corrections_to_legacy(
        cell_coadd.aperture_corrections, legacy_stitched.ap_corr_map, cell_coadd.bbox
    )
    compare_cell_coadd_provenance_to_legacy(cell_coadd.provenance, legacy_cell_coadd)
    if alternates:
        if sky_projection := alternates.get("sky_projection"):
            compare_sky_projection_to_legacy_wcs(
                sky_projection,
                legacy_stitched.wcs,
                TractFrame(
                    skymap=legacy_cell_coadd.identifiers.skymap,
                    tract=legacy_cell_coadd.identifiers.tract,
                    bbox=tract_bbox,
                ),
                cell_coadd.bbox,
                is_fits=True,
            )
        if psf := alternates.get("psf"):
            compare_psf_to_legacy(psf, legacy_stitched.psf, points=psf_points)
        if aperture_corrections := alternates.get("aperture_corrections"):
            compare_aperture_corrections_to_legacy(
                aperture_corrections, legacy_stitched.ap_corr_map, cell_coadd.bbox
            )
        if provenance := alternates.get("provenance"):
            compare_cell_coadd_provenance_to_legacy(provenance, legacy_cell_coadd)


def compare_cell_coadd_provenance_to_legacy(
    provenance: CoaddProvenance, legacy_cell_coadd: MultipleCellCoadd
) -> None:
    """Compare a `.cells.CoaddProvenance` object to a legacy
    `lsst.cell_coadds.MultipleCellCoadd` object.

    Parameters
    ----------
    provenance
        New provenance object to test.
    legacy_cell_coadd
        Legacy coadd to test against.
    """
    from lsst.cell_coadds import ObservationIdentifiers

    for legacy_cell in legacy_cell_coadd.cells.values():
        cell_index = CellIJ.from_legacy(legacy_cell.identifiers.cell)
        prov = provenance[cell_index]
        assert prov is not None, f"Legacy cell {cell_index} has inputs, so its provenance is not empty."
        legacy_table = astropy.table.Table(
            rows=[
                [
                    ids.instrument,
                    ids.visit,
                    ids.detector,
                    ids.day_obs,
                    ids.physical_filter,
                    legacy_input.overlaps_center,
                    legacy_input.overlap_fraction,
                    legacy_input.weight,
                    legacy_input.psf_shape.getIxx(),
                    legacy_input.psf_shape.getIyy(),
                    legacy_input.psf_shape.getIxy(),
                    legacy_input.psf_shape_flag,
                ]
                for ids, legacy_input in legacy_cell.inputs.items()
            ],
            dtype=[
                np.object_,
                np.uint64,
                np.uint16,
                np.uint32,
                np.object_,
                np.bool_,
                np.float64,
                np.float64,
                np.float64,
                np.float64,
                np.float64,
                np.bool_,
            ],
            names=[
                "instrument",
                "visit",
                "detector",
                "day_obs",
                "physical_filter",
                "overlaps_center",
                "overlap_fraction",
                "weight",
                "psf_shape_xx",
                "psf_shape_yy",
                "psf_shape_xy",
                "psf_shape_flag",
            ],
        )
        # For a single cell all 'inputs' are also 'contributions'.
        assert len(legacy_cell.inputs) == len(prov.inputs)
        assert len(legacy_cell.inputs) == len(prov.contributions)
        prov.inputs.sort(["instrument", "visit", "detector"])
        prov.contributions.sort(["instrument", "visit", "detector"])
        legacy_table.sort(["instrument", "visit", "detector"])
        assert_values_equal(prov.inputs["instrument"], prov.contributions["instrument"], label="inputs")
        assert_values_equal(prov.inputs["visit"], prov.contributions["visit"], label="inputs")
        assert_values_equal(prov.inputs["detector"], prov.contributions["detector"], label="inputs")
        assert_values_equal(prov.inputs["instrument"], legacy_table["instrument"], label="inputs")
        assert_values_equal(prov.inputs["visit"], legacy_table["visit"], label="inputs")
        assert_values_equal(prov.inputs["detector"], legacy_table["detector"], label="inputs")
        assert_values_equal(prov.inputs["physical_filter"], legacy_table["physical_filter"], label="inputs")
        assert_values_equal(prov.inputs["day_obs"], legacy_table["day_obs"], label="inputs")
        assert_values_equal(
            prov.contributions["overlaps_center"], legacy_table["overlaps_center"], label="inputs"
        )
        assert_values_equal(
            prov.contributions["overlap_fraction"], legacy_table["overlap_fraction"], label="inputs"
        )
        assert_values_equal(prov.contributions["weight"], legacy_table["weight"], label="inputs")
        assert_values_equal(prov.contributions["psf_shape_xx"], legacy_table["psf_shape_xx"], label="inputs")
        assert_values_equal(prov.contributions["psf_shape_yy"], legacy_table["psf_shape_yy"], label="inputs")
        assert_values_equal(prov.contributions["psf_shape_xy"], legacy_table["psf_shape_xy"], label="inputs")
        assert_values_equal(
            prov.contributions["psf_shape_flag"], legacy_table["psf_shape_flag"], label="inputs"
        )
        for row in prov.inputs:
            polygon_key = ObservationIdentifiers(**{k: row[k] for k in row.keys() if k != "polygon"})
            legacy_polygon = legacy_cell_coadd.common.visit_polygons[polygon_key]
            assert legacy_polygon == row["polygon"].to_legacy()


def compare_cell_coadd_to_legacy_lazy(
    cell_coadd: CellCoadd,
    legacy_exposure: Any,
    *,
    skymap: str,
    tract: int,
    patch: int,
    band: str,
    tract_bbox: Box,
    plane_map: Mapping[str, MaskPlane] | None = None,
    unit: u.UnitBase = u.nJy,
    expect_view: bool | None = None,
    alternates: Mapping[str, Any] | None = None,
    psf_points: XY[np.ndarray] | YX[np.ndarray] | None = None,
    image_atol: float = 0.0,
    variance_atol: float = 0.0,
) -> None:
    """Compare a `.cells.CellCoadd` object to the legacy
    `lsst.afw.image.Exposure` instance it was converted from
    by ``CellCoadd.from_legacy_lazy_coadd``.

    Parameters
    ----------
    cell_coadd
        New coadd to test.
    legacy_exposure
        Legacy `lsst.afw.image.Exposure` to test against.
    skymap
        Expected skymap name, which the legacy exposure does not carry.
    tract
        Expected tract ID.
    patch
        Expected patch sequential ID.
    band
        Expected band name.
    tract_bbox
        Bounding box of the full tract.
    plane_map
        Mapping between new and legacy mask planes; defaults to the planes
        used by legacy (non-cell) coadds like DP2's ``template_coadd``.
    unit
        Expected pixel unit of the coadd.
    expect_view
        Whether to test that the image and variance arrays do or do not
        share memory with ``legacy_exposure``.
    alternates
        A mapping of other versions of one or more (new) components to also
        check against the legacy versions of those components.
    psf_points
        Points to use to compare the PSFs.  Defaults to the centers of the
        coadd's non-missing cells.
    image_atol
        Absolute tolerance for the image pixel comparison.
    variance_atol
        Absolute tolerance for the variance pixel comparison.
    """
    if plane_map is None:
        plane_map = get_legacy_non_cell_coadd_mask_planes()
    compare_masked_image_to_legacy(
        cell_coadd,
        legacy_exposure.getMaskedImage(),
        plane_map=plane_map,
        expect_view=expect_view,
        image_atol=image_atol,
        variance_atol=variance_atol,
    )
    # A legacy (non-cell) coadd has no place for any of these components,
    # so a faithful conversion must not invent them.
    assert cell_coadd.mask_fractions == {}
    assert cell_coadd.noise_realizations == []
    assert cell_coadd.backgrounds.keys() == set()
    assert cell_coadd.backgrounds.subtracted is None
    assert cell_coadd.skymap == skymap
    assert cell_coadd.tract == tract
    assert cell_coadd.patch.id == patch
    assert cell_coadd.band == band
    assert cell_coadd.unit == unit
    _check_cell_coadd_geometry(cell_coadd, tract_bbox)
    assert cell_coadd.sky_projection is cell_coadd.mask.sky_projection
    assert cell_coadd.sky_projection is cell_coadd.variance.sky_projection
    compare_sky_projection_to_legacy_wcs(
        cell_coadd.sky_projection,
        legacy_exposure.getWcs(),
        TractFrame(skymap=skymap, tract=tract, bbox=tract_bbox),
        cell_coadd.bbox,
        is_fits=True,
    )
    if psf_points is None:
        psf_points = cell_center_points(cell_coadd.bounds)
    n_psf_points = compare_psf_to_legacy(
        cell_coadd.psf, legacy_exposure.getPsf(), points=psf_points, rtol=1e-5
    )
    assert n_psf_points > 0, "The legacy PSF could not be evaluated at any of the PSF comparison points."
    compare_aperture_corrections_to_legacy(
        cell_coadd.aperture_corrections,
        legacy_exposure.info.getApCorrMap(),
        cell_coadd.bbox,
        eval_points=psf_points,
        expect_subset_bounds=True,
    )
    compare_cell_coadd_provenance_to_legacy_lazy(cell_coadd.provenance, legacy_exposure, cell_coadd.bounds)
    if alternates:
        if sky_projection := alternates.get("sky_projection"):
            compare_sky_projection_to_legacy_wcs(
                sky_projection,
                legacy_exposure.getWcs(),
                TractFrame(skymap=skymap, tract=tract, bbox=tract_bbox),
                cell_coadd.bbox,
                is_fits=True,
            )
        if psf := alternates.get("psf"):
            assert compare_psf_to_legacy(psf, legacy_exposure.getPsf(), points=psf_points, rtol=1e-5) > 0
        if aperture_corrections := alternates.get("aperture_corrections"):
            compare_aperture_corrections_to_legacy(
                aperture_corrections,
                legacy_exposure.info.getApCorrMap(),
                cell_coadd.bbox,
                eval_points=psf_points,
                expect_subset_bounds=True,
            )
        if provenance := alternates.get("provenance"):
            compare_cell_coadd_provenance_to_legacy_lazy(provenance, legacy_exposure, cell_coadd.bounds)


def compare_cell_coadd_provenance_to_legacy_lazy(
    provenance: CoaddProvenance,
    legacy_exposure: Any,
    bounds: CellGridBounds,
) -> None:
    """Compare a `.cells.CoaddProvenance` object to the
    `lsst.afw.image.CoaddInputs` of the legacy (non-cell) coadd it was
    converted from.

    Parameters
    ----------
    provenance
        New provenance object to test.
    legacy_exposure
        Legacy `lsst.afw.image.Exposure` whose ``info.getCoaddInputs()``
        the provenance should be consistent with.
    bounds
        The cell bounds of the coadd this provenance belongs to.
    """
    coadd_inputs = legacy_exposure.info.getCoaddInputs()
    assert coadd_inputs is not None
    wcs = legacy_exposure.getWcs()
    legacy_by_key: dict[tuple[int, int], Any] = {(row["visit"], row["ccd"]): row for row in coadd_inputs.ccds}
    inputs = provenance.inputs
    prov_keys = {(row["visit"], row["detector"]) for row in inputs}
    # A coadd converted from a larger CoaddInputs (e.g. a postage stamp cut
    # from a whole-tract template) legitimately drops inputs that intersect
    # its bounds nowhere, so this is subset, not equality.
    assert prov_keys <= set(legacy_by_key), "Provenance inputs must be a subset of CoaddInputs ccds."
    instruments = {row["instrument"] for row in inputs}
    assert len(instruments) == 1, "A coadd's inputs must all share one instrument."
    for row in inputs:
        legacy_row = legacy_by_key[(row["visit"], row["detector"])]
        assert row["physical_filter"] == legacy_row["filter"]
        assert row["polygon"].area > 0
    # Group contribution rows by input, checking weights are carried over
    # exactly, and then group them by cell for the geometric checks below.
    contributions_by_input: dict[tuple[int, int], list[Any]] = {}
    contributions_by_cell: dict[CellIJ, list[Any]] = {}
    for row in provenance.contributions:
        key = (row["visit"], row["detector"])
        assert key in prov_keys
        contributions_by_input.setdefault(key, []).append(row)
        contributions_by_cell.setdefault(CellIJ(i=row["cell_i"], j=row["cell_j"]), []).append(row)
    for key, rows in contributions_by_input.items():
        assert rows, f"Input (visit={key[0]}, detector={key[1]}) must contribute somewhere."
        assert_values_equal(
            np.array([row["weight"] for row in rows]),
            np.full(len(rows), legacy_by_key[key]["weight"]),
            rtol=1e-12,
            label="contributions[weight]",
        )
    overlap = np.asarray(provenance.contributions["overlap_fraction"], dtype=np.float64)
    assert np.all((overlap > 0.0) & (overlap <= 1.0)), "Overlap fractions must be valid cell fractions."
    assert set(contributions_by_cell) <= set(bounds.cell_indices()), (
        "Contributions must be on non-missing cells."
    )
    for cell, rows in contributions_by_cell.items():
        bbox = bounds.grid.bbox_of(cell)
        overlapping = {
            (row["visit"], row["ccd"])
            for row in coadd_inputs.ccds.subsetContaining(
                bbox.center.to_legacy_float_point(), wcs, includeValidPolygon=True
            )
        }
        keys = {(row["visit"], row["detector"]) for row in rows}
        assert overlapping <= keys, "Inputs overlapping a cell center must contribute to that cell."
        centered = {(row["visit"], row["detector"]) for row in rows if row["overlaps_center"]}
        assert centered == overlapping, "overlaps_center must match which inputs cover the cell center."


def compare_aperture_corrections_to_legacy(
    aperture_corrections: Mapping[str, BaseField | None],
    legacy_ap_corr_map: Any,
    subimage_bbox: Box,
    *,
    eval_points: XY[np.ndarray] | YX[np.ndarray] | None = None,
    expect_subset_bounds: bool = False,
    rtol: float = 1e-5,
) -> None:
    """Test an aperture correction `dict` by comparing it to an equivalent
    `lsst.afw.image.ApCorrMap`.

    Parameters
    ----------
    aperture_corrections
        Dictionary to test.  A name that maps to `None` is expected to have no
        usable value anywhere in the equivalent legacy field.
    legacy_ap_corr_map : ``lsst.afw.image.ApCorrMap``
        Equivalent legacy aperture correction map.
    subimage_bbox
        Bounding box for full-image tests.
    eval_points
        Points at which to compare field values, forwarded to
        `~tadpl.tests.compare_field_to_legacy`.  This also disables
        image-rendering comparison checks.
    expect_subset_bounds
        If `True`, expect ``field.bounds`` to be contained by
        ``legacy_field.getBBox()``, not equal to it.
    rtol
        Relative tolerance for the evaluation-point field-value comparison,
        forwarded to `~tadpl.tests.compare_field_to_legacy`.
    """
    from lsst.pex.exceptions import DomainError

    assert aperture_corrections.keys() == set(legacy_ap_corr_map.keys())
    for name, field in aperture_corrections.items():
        legacy_field = legacy_ap_corr_map[name]
        if field is None:
            points = Box.from_legacy(legacy_field.getBBox()).meshgrid(n=3).map(np.ravel)
            for p in arrays_to_legacy_points(points.x, points.y):
                try:
                    value = legacy_field.evaluate(p)
                except DomainError:
                    continue
                assert not np.isfinite(value), f"Aperture correction {name} is unusable but not in legacy"
            continue
        compare_field_to_legacy(
            field,
            legacy_field,
            subimage_bbox,
            eval_points=eval_points,
            expect_subset_bounds=expect_subset_bounds,
            rtol=rtol,
        )


def compare_observation_summary_stats_to_legacy(
    summary_stats: ObservationSummaryStats,
    legacy_summary_stats: Any,
) -> None:
    """Test an ObservationSummaryStats object by comparing it to an equivalent
    `lsst.afw.image.ExposureSummaryStats`.

    Parameters
    ----------
    summary_stats
        Struct to test.
    legacy_summary_stats : ``lsst.afw.image.ExposureSummaryStats``
        Equivalent legacy struct.
    """
    for field in dataclasses.fields(legacy_summary_stats):
        # Always skip version since that field has no meaning in the new
        # type.
        if field.name == "version":
            continue
        a = getattr(legacy_summary_stats, field.name)
        b = getattr(summary_stats, field.name)
        assert_values_equal(a, b, label=field.name)


def compare_amplifier_to_legacy(
    amplifier: Amplifier,
    legacy_amplifier: Any,
    *,
    is_raw_assembled: bool,
    expect_nominal_calibrations: bool = True,
) -> None:
    """Compare an `~.cameras.Amplifier` to a legacy
    `lsst.afw.cameraGeom.Amplifier`.

    Parameters
    ----------
    amplifier
        Amplifier to compare.
    legacy_amplifier
        Legacy `lsst.afw.cameraGeom.Amplifier` to compare against.
    is_raw_assembled
        Whether the raw geometry is expected to be the assembled-raw
        geometry (`True`) or the unassembled-raw geometry (`False`).
    expect_nominal_calibrations
        Whether the amplifier is expected to carry nominal calibrations.
    """
    assert legacy_amplifier.getName() == amplifier.name
    assert Box.from_legacy(legacy_amplifier.getBBox()) == amplifier.bbox
    if is_raw_assembled:
        raw_geom = amplifier.assembled_raw_geometry
    else:
        raw_geom = amplifier.unassembled_raw_geometry
    assert raw_geom is not None
    assert ReadoutCorner.from_legacy(legacy_amplifier.getReadoutCorner()) == raw_geom.readout_corner
    assert Box.from_legacy(legacy_amplifier.getRawBBox()) == raw_geom.bbox
    assert Box.from_legacy(legacy_amplifier.getRawDataBBox()) == raw_geom.data_bbox
    assert legacy_amplifier.getRawFlipX() == raw_geom.flip_x
    assert legacy_amplifier.getRawFlipY() == raw_geom.flip_y
    assert legacy_amplifier.getRawXYOffset().getX() == raw_geom.x_offset
    assert legacy_amplifier.getRawXYOffset().getY() == raw_geom.y_offset
    assert (
        Box.from_legacy(legacy_amplifier.getRawHorizontalOverscanBBox()) == raw_geom.horizontal_overscan_bbox
    )
    assert Box.from_legacy(legacy_amplifier.getRawVerticalOverscanBBox()) == raw_geom.vertical_overscan_bbox
    if raw_geom.horizontal_prescan_bbox is None:
        # `Box` requires a positive size, so an amplifier with no prescan
        # region carries `None` here.
        assert legacy_amplifier.getRawPrescanBBox().isEmpty()
    else:
        assert Box.from_legacy(legacy_amplifier.getRawPrescanBBox()) == raw_geom.horizontal_prescan_bbox
    if expect_nominal_calibrations:
        assert amplifier.nominal_calibrations is not None
        assert_values_equal(
            legacy_amplifier.getGain(),
            amplifier.nominal_calibrations.gain,
            equal_nan=True,
            label="gain",
        )
        assert_values_equal(
            legacy_amplifier.getReadNoise(),
            amplifier.nominal_calibrations.read_noise,
            equal_nan=True,
            label="read_noise",
        )
        assert_values_equal(
            legacy_amplifier.getSaturation(),
            amplifier.nominal_calibrations.saturation,
            equal_nan=True,
            label="saturation",
        )
        assert_values_equal(
            legacy_amplifier.getSuspectLevel(),
            amplifier.nominal_calibrations.suspect_level,
            equal_nan=True,
            label="suspect_level",
        )
        assert_values_equal(
            legacy_amplifier.getLinearityCoeffs(),
            amplifier.nominal_calibrations.linearity_coefficients,
            label="linearity_coefficients",
        )
        assert legacy_amplifier.getLinearityType() == amplifier.nominal_calibrations.linearity_type


def compare_detector_to_legacy(
    detector: Detector,
    legacy_detector: Any,
    *,
    is_raw_assembled: bool,
    expect_nominal_calibrations: bool = True,
) -> None:
    """Compare a `~.cameras.Detector` to a `lsst.afw.cameraGeom.Detector`.

    Parameters
    ----------
    detector
        Detector to compare.
    legacy_detector
        Legacy `lsst.afw.cameraGeom.Detector` to compare against.
    is_raw_assembled
        Whether the raw geometry is expected to be the assembled-raw
        geometry (`True`) or the unassembled-raw geometry (`False`).
    expect_nominal_calibrations
        Whether the detector's amplifiers are expected to carry nominal
        calibrations.
    """
    from lsst.afw.cameraGeom import FIELD_ANGLE, FOCAL_PLANE, PIXELS

    assert legacy_detector.getName() == detector.name
    assert legacy_detector.getId() == detector.id
    assert DetectorType.from_legacy(legacy_detector.getType()) == detector.type
    assert Box.from_legacy(legacy_detector.getBBox()) == detector.bbox
    assert legacy_detector.getSerial() == detector.serial
    legacy_orientation = legacy_detector.getOrientation()
    assert legacy_orientation.getFpPosition3().getX() == detector.orientation.focal_plane_x
    assert legacy_orientation.getFpPosition3().getY() == detector.orientation.focal_plane_y
    assert legacy_orientation.getFpPosition3().getZ() == detector.orientation.focal_plane_z
    assert legacy_orientation.getReferencePoint().getX() == detector.orientation.pixel_reference_x
    assert legacy_orientation.getReferencePoint().getY() == detector.orientation.pixel_reference_y
    assert legacy_orientation.getYaw().asRadians() == detector.orientation.yaw.to_value(u.rad)
    assert legacy_orientation.getPitch().asRadians() == detector.orientation.pitch.to_value(u.rad)
    assert legacy_orientation.getRoll().asRadians() == detector.orientation.roll.to_value(u.rad)
    assert legacy_detector.getPixelSize().getX() == detector.pixel_size
    assert legacy_detector.getPhysicalType() == detector.physical_type
    for amplifier, legacy_amplifier in zip(detector.amplifiers, legacy_detector.getAmplifiers(), strict=True):
        compare_amplifier_to_legacy(
            amplifier,
            legacy_amplifier,
            is_raw_assembled=is_raw_assembled,
            expect_nominal_calibrations=expect_nominal_calibrations,
        )
    pixel_xy = detector.bbox.meshgrid(n=3).map(lambda z: z.ravel().astype(np.float64))
    pixel_legacy_points = arrays_to_legacy_points(y=pixel_xy.y, x=pixel_xy.x)
    fp_legacy_points = legacy_detector.transform(pixel_legacy_points, PIXELS, FOCAL_PLANE)
    check_transform(
        detector.to_focal_plane,
        pixel_xy,
        legacy_points_to_xy_array(fp_legacy_points),
        detector.frame,
        detector.to_focal_plane.out_frame,
        in_atol=1e-9 * u.pix,
        out_atol=1e-7 * detector.to_focal_plane.out_frame.unit,
    )
    fa_legacy_points = legacy_detector.transform(pixel_legacy_points, PIXELS, FIELD_ANGLE)
    check_transform(
        detector.to_field_angle,
        pixel_xy,
        legacy_points_to_xy_array(fa_legacy_points),
        detector.frame,
        detector.to_field_angle.out_frame,
        in_atol=1e-9 * u.pix,
        out_atol=1e-7 * u.arcsec,
    )
