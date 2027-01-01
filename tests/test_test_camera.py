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

"""Tests for the TestCamera synthetic camera and its observations."""

from __future__ import annotations

import collections
import dataclasses
import itertools
from collections.abc import Mapping
from typing import Any

import astropy.time
import astropy.units as u
import numpy as np
import pytest
from astro_metadata_translator import ObservationInfo
from astropy.coordinates import Angle, SkyCoord
from tadpl.fields import ChebyshevField
from tadpl.psfs import GaussianPointSpreadFunction
from tadpl.tests.scene import Defect, PointSource

import lsst.sphgeom
from lsst.daf.butler import DimensionRecord
from lsst.daf.butler.tests.utils import create_populated_sqlite_registry
from lsst.images import XY, YX, Box
from lsst.images.cameras import DetectorType
from lsst.images.tests import assert_values_equal
from lsst.images.tests.camera import _DEFAULT_DETECTOR_SHAPES, TestCamera

POINTING = SkyCoord(ra=10.0 * u.deg, dec=+30.0 * u.deg, frame="icrs")
ROTATION = 40.0 * u.deg

_THREE_TYPES: Mapping[str, YX[int]] = {
    "a": YX(y=40, x=44),
    "b": YX(y=36, x=40),
    "c": YX(y=38, x=42),
}


@dataclasses.dataclass(frozen=True)
class _Design:
    """What `TestCamera.build` is specified to produce.

    This avoids duplicating `TestCamera` definitions and logic where it can,
    but sometimes it doesn't have much choice.
    """

    n_rows: int = 2
    n_cols: int = 2
    detector_shapes: Mapping[str, YX[int]] = dataclasses.field(
        default_factory=lambda: _DEFAULT_DETECTOR_SHAPES.copy()
    )
    pixel_size: u.Quantity = 0.01 * u.mm
    detector_gap: u.Quantity = 1.0 * u.mm
    pixel_scale: u.Quantity = 0.2 * u.arcsec
    has_parity_flip: bool = False
    wfs_physical_type: str | None = "type1"
    detector_rotations: Mapping[int, u.Quantity] = dataclasses.field(default_factory=dict)

    def build(self) -> TestCamera:
        return TestCamera.build(
            pixel_scale=self.pixel_scale,
            has_parity_flip=self.has_parity_flip,
            pixel_size=self.pixel_size,
            n_detector_rows=self.n_rows,
            n_detector_cols=self.n_cols,
            detector_shapes=self.detector_shapes,
            wfs_physical_type=self.wfs_physical_type,
            detector_gap=self.detector_gap,
            detector_rotations=self.detector_rotations,
        )

    @property
    def step(self) -> u.Quantity:
        """Spacing between adjacent cell centers."""
        largest = max(max(shape.x, shape.y) for shape in self.detector_shapes.values())
        return largest * self.pixel_size + self.detector_gap

    def physical_type(self, row: int) -> str:
        keys = list(self.detector_shapes)
        return keys[row % len(keys)]

    def cell_center(self, row: int, col: int) -> XY[float]:
        """Focal-plane position of a grid cell center, in focal-plane units."""
        pitch = self.step.to_value(self.pixel_size.unit)
        return XY(
            x=(col - (self.n_cols - 1) / 2.0) * pitch,
            y=(row - (self.n_rows - 1) / 2.0) * pitch,
        )

    def science_cells(self) -> list[tuple[int, int, int]]:
        """``(detector_id, row, col)`` over the science cells, numbered the
        way ``build``'s ID contract numbers them.
        """
        cells: list[tuple[int, int, int]] = []
        detector_id = 0
        for row in range(self.n_rows):
            for col in range(self.n_cols):
                if self.wfs_physical_type is not None and (row, col) == (self.n_rows - 1, self.n_cols - 1):
                    continue
                detector_id += 1
                cells.append((detector_id, row, col))
        return cells


def _unit_vector(sky_coord: SkyCoord) -> lsst.sphgeom.UnitVector3d:
    icrs = sky_coord.icrs
    ra = icrs.ra.radian
    dec = icrs.dec.radian
    return lsst.sphgeom.UnitVector3d(
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    )


def _one_observation(camera: TestCamera, **kwargs: Any) -> ObservationInfo:
    return next(camera.generate_observations(pointing=POINTING, rotation=ROTATION, **kwargs))


def test_build_defaults() -> None:
    """Test simple attributes and geometric invariants of TestCamera.build
    with default arguments.
    """
    camera = TestCamera.build()
    assert camera.name == "Cam2"
    assert camera.physical_filters == {"Cam2-G": "g", "Cam2-R1": "r", "Cam2-R2": "r"}
    assert camera.observing_day_offset == 12.0 * u.h
    assert camera.observation_id_limit == 1024
    assert camera.saturation_level == {}
    assert camera.defects == {}
    # The smallest camera the helper can build is already heterogeneous.
    assert len(set(_DEFAULT_DETECTOR_SHAPES.values())) == 2
    assert sorted(camera.detectors) == [1, 2, 3, 4, 5]
    # Half a chip (128 px of 0.01 mm) plus half a 1.0 mm gap: every cell of
    # the default camera sits 1.14 mm off the optical axis.
    wfs = [camera.detectors[4], camera.detectors[5]]
    assert [d.name for d in wfs] == [
        TestCamera.detector_name(2, 1, "intra"),
        TestCamera.detector_name(2, 1, "extra"),
    ]
    assert [d.type for d in wfs] == [DetectorType.WAVEFRONT] * 2
    assert sum(d.orientation.focal_plane_x for d in wfs) / 2 == pytest.approx(1.14)
    assert all(d.orientation.focal_plane_y == pytest.approx(1.14) for d in wfs)


def test_build_saturation_and_defects() -> None:
    """build() resolves science detector-ID and physical-type keys into
    per-detector mappings that cover only science detectors.
    """
    hot_column = Defect(bbox=Box.factory[0:120, 0:1], value=10.0 * u.electron)
    stuck_pixel = Defect(bbox=Box.factory[60:61, 3:4], value=0.0 * u.electron)
    camera = TestCamera.build(
        saturation_level={
            "type1": 1e4 * u.electron,
            1: 5e3 * u.electron,
        },
        defects={"type1": [hot_column], 2: [stuck_pixel]},
    )
    # Default grid: detectors 1 and 2 are type1, 3 is type2, and detectors 4
    # and 5 are the (type1-chip) wavefront sensors, which take no saturation
    # levels or defects.
    assert camera.saturation_level == {
        1: 5e3 * u.electron,
        2: 1e4 * u.electron,
    }
    assert camera.defects == {
        1: [hot_column],
        2: [hot_column, stuck_pixel],
    }


def test_setup_scene_options() -> None:
    """setup_scene_options resolves against an existing camera, and omitted
    arguments leave their attribute untouched.
    """
    stuck_pixel = Defect(bbox=Box.factory[60:61, 3:4], value=0.0 * u.electron)
    camera = TestCamera.build()
    camera.setup_scene_options(defects={2: [stuck_pixel]})
    assert camera.defects == {2: [stuck_pixel]}
    assert camera.saturation_level == {}
    camera.setup_scene_options(saturation_level={"type1": 1e4 * u.electron})
    assert camera.defects == {2: [stuck_pixel]}
    # Default grid: only the science type1 detectors (1 and 2) resolve.
    assert camera.saturation_level == {1: 1e4 * u.electron, 2: 1e4 * u.electron}
    camera.setup_scene_options(defects={})
    assert camera.defects == {}


_BAD_PIXEL = Defect(bbox=Box.factory[60:61, 3:4], value=0.0 * u.electron)


@pytest.mark.parametrize(
    ("kwargs", "exception", "message"),
    [
        ({"saturation_level": {"nope": 1.0 * u.electron}}, LookupError, "saturation_level key 'nope'"),
        ({"saturation_level": {99: 1.0 * u.electron}}, LookupError, "saturation_level key 99"),
        (
            {"saturation_level": {4: 1.0 * u.electron}},
            ValueError,
            r"saturation_level key 4 names a WAVEFRONT",
        ),
        ({"defects": {"nope": [_BAD_PIXEL]}}, LookupError, "defects key 'nope'"),
        ({"defects": {99: [_BAD_PIXEL]}}, LookupError, "defects key 99"),
        ({"defects": {5: [_BAD_PIXEL]}}, ValueError, r"defects key 5 names a WAVEFRONT"),
    ],
)
def test_setup_scene_options_bad_keys(
    kwargs: dict[str, Any], exception: type[Exception], message: str
) -> None:
    """Scene option keys must name science detectors or physical types."""
    with pytest.raises(exception, match=message):
        TestCamera.build(**kwargs)


def test_make_observation_scenes() -> None:
    """make_observation_scenes wires camera state and per-observation options
    into one Scene per science detector.
    """
    hot_column = Defect(bbox=Box.factory[0:120, 0:1], value=10.0 * u.electron)
    extra_pixel = Defect(bbox=Box.factory[10:11, 10:11], value=3.0 * u.electron)
    camera = TestCamera.build(
        saturation_level={"type1": 1e4 * u.electron},
        defects={"type1": [hot_column]},
    )
    obs_info = _one_observation(camera)
    psf = GaussianPointSpreadFunction(sigma=1.5, bounds=Box.factory[0:200, 0:200], stamp_size=11)
    scaling = ChebyshevField(
        bounds=Box.factory[0:200, 0:200],
        coefficients=np.array([[2.0]]),
        unit=u.nJy / u.electron,
    )
    source = PointSource(ra=POINTING.ra, dec=POINTING.dec, flux=1e6 * u.nJy)
    scenes = camera.make_observation_scenes(
        obs_info,
        psfs={1: psf},
        photometric_scalings={2: scaling},
        psf_fwhm=3.0 * u.pix,
        bg_noise_variance=4.0 * u.nJy**2,
        sources=[source],
        defects={2: [extra_pixel]},
        mask_planes={"MY_PLANE": "Because I can."},
    )
    # Default grid: detectors 1 and 2 are type1, 3 is type2, 4 and 5 are
    # wavefront sensors.
    assert set(scenes) == {1, 2, 3}
    for detector_id, scene in scenes.items():
        assert scene.bbox == camera.detectors[detector_id].bbox
        assert scene.unit == u.nJy
        assert scene.bg_noise_variance == 4.0 * u.nJy**2
        assert scene.source_noise_gain == 1.0 * u.electron
        assert scene.sources == [source]
        assert scene.mask_planes == {"MY_PLANE": "Because I can."}
    assert scenes[1].psf is psf
    assert scenes[1].photometric_scaling is not scaling
    assert scenes[2].photometric_scaling is scaling
    for detector_id in (2, 3):
        assert isinstance(scenes[detector_id].psf, GaussianPointSpreadFunction)
        assert scenes[detector_id].psf.sigma == pytest.approx(3.0 / 2.3548200450309493)
    assert scenes[1].saturation_level == 1e4 * u.electron
    assert scenes[2].saturation_level == 1e4 * u.electron
    assert scenes[3].saturation_level is None
    assert scenes[1].defects == [hot_column]
    assert scenes[2].defects == [hot_column, extra_pixel]
    assert scenes[3].defects == []


def test_make_observation_scenes_defaults() -> None:
    """Omitted options leave SceneFields at their zero/empty defaults, and
    background noise defaults to zero in the scene units.
    """
    camera = TestCamera.build()
    scenes = camera.make_observation_scenes(_one_observation(camera), unit=u.electron)
    assert set(scenes) == {1, 2, 3}
    assert scenes[1].bg_noise_variance == 0.0 * u.electron**2
    assert scenes[1].defects == []
    assert scenes[1].mask_planes == {}


def test_make_observation_scenes_render() -> None:
    """Scenes from make_observation_scenes render end to end."""
    stuck_pixel = Defect(bbox=Box.factory[60:61, 3:4], value=0.0 * u.electron)
    camera = TestCamera.build(saturation_level={1: 100.0 * u.nJy}, defects={1: [stuck_pixel]})
    obs_info = _one_observation(camera)
    # Detector pixel grids are centered on the field origin, so ask the
    # scene's own projection where the detector center points.
    center = camera.make_observation_scenes(obs_info)[1].sky_projection.pixel_to_sky(
        camera.detectors[1].bbox.center
    )
    source = PointSource(ra=center.ra, dec=center.dec, flux=1e5 * u.nJy)
    scenes = camera.make_observation_scenes(obs_info, sources=[source])
    masked_image = scenes[1].render_scene(rng=np.random.default_rng(7))
    assert masked_image.bbox == camera.detectors[1].bbox
    assert masked_image.image.array.max() == pytest.approx(100.0, rel=1e-3)
    assert masked_image.variance.array.max() > 0


@pytest.mark.parametrize(
    ("kwargs", "exception", "message"),
    [
        ({"psfs": {99: None}}, LookupError, "psfs key 99"),
        ({"psfs": {4: None}}, ValueError, r"psfs key 4 names a WAVEFRONT"),
        ({"psfs": {"type1": None}}, LookupError, r"psfs key 'type1' must be a detector ID"),
        ({"photometric_scalings": {"type1": None}}, LookupError, "must be a detector ID"),
        ({"defects": {5: []}}, ValueError, r"defects key 5 names a WAVEFRONT"),
        ({"defects": {99: []}}, LookupError, "defects key 99"),
    ],
)
def test_make_observation_scenes_bad_keys(
    kwargs: dict[str, Any], exception: type[Exception], message: str
) -> None:
    """Scene option mapping keys must name science detector IDs."""
    camera = TestCamera.build()
    with pytest.raises(exception, match=message):
        camera.make_observation_scenes(_one_observation(camera), **kwargs)


@pytest.mark.parametrize(
    "design",
    [
        _Design(),
        _Design(n_rows=3, n_cols=4, detector_rotations={4: 90 * u.deg, 8: 270 * u.deg}),
        _Design(n_rows=4, n_cols=2, detector_shapes=_THREE_TYPES, wfs_physical_type="b"),
        _Design(n_rows=3, n_cols=3, detector_shapes={"solo": YX(y=20, x=24)}, wfs_physical_type=None),
        _Design(n_rows=2, n_cols=3, detector_shapes={"wide": YX(y=20, x=65)}, wfs_physical_type="wide"),
        _Design(
            n_rows=3,
            n_cols=3,
            detector_shapes={"big": YX(y=32, x=64), "small": YX(y=28, x=60)},
            wfs_physical_type="big",
            pixel_size=0.015 * u.mm,
            detector_gap=3.0 * u.mm,
        ),
    ],
    ids=["default", "wide-grid", "three-types", "one-type", "odd-chip", "coarse-units"],
)
def test_grid_layout(design: _Design) -> None:
    """Test the grid layout generated by `TestCamera.build` for various
    parameters.
    """
    camera = design.build()
    detectors = camera.detectors
    cells = design.science_cells()
    n_wfs = 2 if design.wfs_physical_type is not None else 0
    assert sorted(detectors) == list(range(1, len(cells) + n_wfs + 1))
    names = [d.name for d in detectors.values()]
    assert len(set(names)) == len(names)
    for detector_id, row, col in cells:
        detector = detectors[detector_id]
        physical_type = design.physical_type(row)
        assert detector.name == TestCamera.detector_name(row, col)
        assert detector.type is DetectorType.SCIENCE
        assert detector.physical_type == physical_type
        assert detector.bbox.shape == design.detector_shapes[physical_type]
        assert detector.bbox == camera.frames.detector(detector_id).bbox
        assert_values_equal(
            detector.orientation.yaw,
            design.detector_rotations.get(detector_id, 0.0 * u.rad),
            wrap_angles=True,
        )
        cell_center = design.cell_center(row, col)
        assert_values_equal(detector.orientation.focal_plane_x, cell_center.x)
        assert_values_equal(detector.orientation.focal_plane_y, cell_center.y)
        # Cells are sized to the largest detector in either orientation, so
        # a rotated detector never overlaps a neighboring cell.
        shape = design.detector_shapes[physical_type]
        assert max(shape.x, shape.y) * detector.pixel_size < design.step.to_value(design.pixel_size.unit)
    wfs = [detectors[i] for i in sorted(detectors) if detectors[i].type is DetectorType.WAVEFRONT]
    if design.wfs_physical_type is None:
        assert not wfs
        return
    assert [d.id for d in wfs] == [len(cells) + 1, len(cells) + 2]
    assert [d.name for d in wfs] == [
        TestCamera.detector_name(design.n_rows, design.n_cols - 1, label) for label in ("intra", "extra")
    ]
    chip = design.detector_shapes[design.wfs_physical_type]
    widths = [d.bbox.shape.x for d in wfs]
    assert [d.bbox.shape.y for d in wfs] == [chip.y, chip.y]
    assert sum(widths) == chip.x
    assert max(widths) - min(widths) <= 1
    assert all(d.physical_type == design.wfs_physical_type for d in wfs)
    # The pair spans exactly one chip's pixels in its cell, with the
    # lower-ID (intra-raft) half on the side facing the science grid.
    cell_center = design.cell_center(design.n_rows - 1, design.n_cols - 1)
    half_pixel = design.pixel_size.value / 2
    assert_values_equal(
        wfs[0].orientation.focal_plane_x - widths[0] * half_pixel,
        cell_center.x - chip.x * half_pixel,
        atol=1e-15,
    )
    assert_values_equal(
        wfs[1].orientation.focal_plane_x + widths[1] * half_pixel,
        cell_center.x + chip.x * half_pixel,
        atol=1e-15,
    )
    assert_values_equal(wfs[0].orientation.focal_plane_y, cell_center.y)
    assert_values_equal(wfs[1].orientation.focal_plane_y, cell_center.y)


def _xy_angular_separation(a: XY[float], b: XY[float], unit: u.UnitBase) -> Angle:
    """Compute the angular separation betweeen two lon/lat coordinates
    expressed as `XY` instances (e.g. field angle coordinates).
    """
    # We use SkyCoord just to call its `separation` method; we don't care
    # what the frame is as long as it's the same.
    return SkyCoord(a.x, a.y, unit=unit).separation(SkyCoord(b.x, b.y, unit=unit))


@pytest.mark.parametrize(
    "design",
    [
        _Design(),
        _Design(has_parity_flip=True),
        _Design(
            n_rows=3,
            n_cols=3,
            detector_shapes={"big": YX(y=32, x=64), "small": YX(y=28, x=60)},
            wfs_physical_type="big",
            pixel_scale=0.5 * u.arcsec,
            pixel_size=0.015 * u.mm,
            detector_gap=3.0 * u.mm,
            detector_rotations={5: 90 * u.deg},
        ),
    ],
    ids=["default", "parity-flip", "coarse-scale"],
)
def test_sky_geometry(design: _Design) -> None:
    """Test that `generate_observations` and `make_sky_projections` produce
    observations consistent with the camera geometry.
    """
    camera = design.build()
    rng = np.random.default_rng(42)
    observation = _one_observation(camera, dither=0.05 * u.deg, rng=rng)
    projections = camera.make_sky_projections(observation)

    for detector_id, detector in camera.detectors.items():
        proj = projections[detector_id]
        fp_to_pixels = camera.frames[camera.frames.focal_plane(), camera.frames.detector(detector_id)]
        pixels_to_fa = camera.frames[camera.frames.detector(detector_id), camera.frames.field_angle()]
        # Transforming a point far off a detector would be a bad idea on
        # most real sky projections (which polynomials that can extrapolate
        # badly), but these are pure TAN.
        pixel_boresight = fp_to_pixels.apply_forward_q(x=0.0 * u.mm, y=0.0 * u.mm)
        sky_boresight = proj.pixel_to_sky(pixel_boresight)
        assert_values_equal(sky_boresight, observation.tracking_radec, atol=1e-6 * u.arcsec)
        # Transform a point on the FIELD_ANGLE y axis via the sky projection,
        # to check the rotation angle convention.
        pixel_y_unit = fp_to_pixels.apply_forward_q(x=0.0 * u.mm, y=1.0 * u.mm)
        sky_y_unit = proj.pixel_to_sky(pixel_y_unit)
        assert_values_equal(
            sky_boresight.position_angle(sky_y_unit),
            observation.boresight_rotation_angle,
            atol=1e-6 * u.arcsec,
        )
        # Test that the distances between detector corners, the boresight, and
        # our y-axis point all have the same angular separation on the sky and
        # in field angle coordinates, and that this is approximately the pixel
        # size multiplied by the pixel scale.
        pixel_points = list(detector.bbox.boundary())
        # Switch from "pix" Quantities to plain floats, since that's what the
        # most methods use for pixels.
        pixel_points.append(XY(x=pixel_boresight.x.to_value(u.pix), y=pixel_boresight.y.to_value(u.pix)))
        pixel_points.append(XY(x=pixel_y_unit.x.to_value(u.pix), y=pixel_y_unit.y.to_value(u.pix)))
        for pixel_a, pixel_b in itertools.combinations(pixel_points, r=2):
            sky_distance = proj.pixel_to_sky(pixel_a).separation(proj.pixel_to_sky(pixel_b))
            fp_distance = _xy_angular_separation(
                pixels_to_fa.apply_forward(pixel_a),
                pixels_to_fa.apply_forward(pixel_b),
                unit=camera.frames.field_angle().unit,
            )
            assert_values_equal(sky_distance, fp_distance, atol=1e-6 * u.arcsec)
            pixel_distance = np.hypot(pixel_a.x - pixel_b.x, pixel_a.y - pixel_b.y)
            # These are small angles, so ignoring the fact that they're angles
            # on a sphere actually works *really* well.
            assert_values_equal(sky_distance, pixel_distance * design.pixel_scale, atol=0.01 * u.arcsec)
        # Check that we can convert the projection to FITS, and that the CD
        # matrix determinant matches the pixel scale and whether there's a
        # flip.
        fits_wcs = proj.as_fits_wcs(bbox=detector.bbox)
        assert fits_wcs is not None
        expected_cd_det = design.pixel_scale.to_value(u.deg) ** 2
        if design.has_parity_flip:
            expected_cd_det *= -1
        assert_values_equal(np.linalg.det(fits_wcs.wcs.cd), expected_cd_det, rtol=1e-8)


def test_focal_plane_units() -> None:
    """Test that the ``pixel_size`` parameter to TestCamera.build sets the
    units for the focal plane frame.
    """
    reference = _Design(pixel_size=0.01 * u.mm, detector_gap=1.0 * u.mm).build()
    microns = _Design(pixel_size=10.0 * u.um, detector_gap=1.0 * u.mm).build()
    assert microns.frames.focal_plane().unit == u.um
    per_micron = (1.0 * u.mm).to_value(u.um)
    assert set(microns.detectors) == set(reference.detectors)
    for detector_id, detector in reference.detectors.items():
        other = microns.detectors[detector_id]
        assert other.bbox == detector.bbox
        assert_values_equal(other.pixel_size, detector.pixel_size * per_micron, rtol=1e-12)
        assert_values_equal(
            other.orientation.focal_plane_x, detector.orientation.focal_plane_x * per_micron, rtol=1.0e-12
        )
        assert_values_equal(
            other.orientation.focal_plane_y, detector.orientation.focal_plane_y * per_micron, rtol=1.0e-12
        )
        footprint = detector.bbox.to_polygon()
        a = footprint.transform(other.to_focal_plane)
        b = footprint.transform(detector.to_focal_plane)
        assert_values_equal(
            a.x_vertices, b.x_vertices * per_micron, atol=1.0e-9, label=f"detector {detector_id} x"
        )
        assert_values_equal(
            a.y_vertices, b.y_vertices * per_micron, atol=1.0e-9, label=f"detector {detector_id} y"
        )


def test_observations_sequence() -> None:
    """Test the counters and other non-random fields produced by
    generate_observations.
    """
    camera = _Design().build()
    start = astropy.time.Time("2024-06-01T06:00:00", scale="tai")
    requested = 30.0 * u.s
    shutter = 1.0 * u.s
    gap = 5.0 * u.s
    spacing = requested + 2 * shutter + gap
    observations = list(
        itertools.islice(
            camera.generate_observations(
                start=start,
                requested_duration=requested,
                shutter_duration=shutter,
                gap_duration=gap,
                pointing=POINTING,
                rotation=ROTATION,
            ),
            4,
        )
    )
    assert len(observations) == 4
    for i, observation in enumerate(observations):
        assert observation.instrument == camera.name
        assert observation.exposure_id == i + 1
        assert observation.visit_id == i + 1
        assert observation.observation_counter == i + 1
        assert observation.observation_type == "science"
        assert observation.exposure_group == f"{i + 1}"
        assert observation.physical_filter == "Cam2-G"  # first entry, absent an rng
        assert observation.datetime_begin == start + i * astropy.time.TimeDelta(spacing)
        assert_values_equal(
            observation.datetime_end - observation.datetime_begin, 30.0 * u.s, atol=1e-12 * u.s
        )
        assert_values_equal(observation.exposure_time, 30.0 * u.s)
        assert_values_equal(observation.exposure_time_requested, 30.0 * u.s)
    # A finite pointing or rotation sequence ends the otherwise endless run.
    assert len(list(camera.generate_observations(pointing=iter([POINTING] * 3), rotation=ROTATION))) == 3
    rotations = iter([0.0 * u.deg, 90.0 * u.deg, 180.0 * u.deg])
    assert len(list(camera.generate_observations(pointing=POINTING, rotation=rotations))) == 3
    endless = camera.generate_observations(pointing=POINTING, rotation=ROTATION)
    assert len(list(itertools.islice(endless, 7))) == 7


def test_observations_randomness() -> None:
    """Test the random fields populated by generate_observations."""
    camera = _Design().build()
    jittered = list(
        itertools.islice(
            camera.generate_observations(
                time_jitter=2.0 * u.s, pointing=POINTING, rotation=ROTATION, rng=np.random.default_rng(42)
            ),
            5,
        )
    )
    begins = [o.datetime_begin for o in jittered]
    assert {round((b - a).sec, 6) for a, b in zip(begins, begins[1:])} == {30.0 + 2 * 1.0 + 5.0}
    durations = {round((o.datetime_end - o.datetime_begin).sec, 6) for o in jittered}
    assert len(durations) == 5  # every exposure came out a different length
    assert all(abs(d - 30.0) < 8.0 for d in durations)  # 2 s of jitter, 5 draws
    dithered = list(
        itertools.islice(
            camera.generate_observations(
                dither=0.1 * u.deg, pointing=POINTING, rotation=ROTATION, rng=np.random.default_rng(3)
            ),
            4,
        )
    )
    separations = [POINTING.separation(o.tracking_radec) for o in dithered]
    assert all(0.0 * u.deg <= s <= 0.1 * u.deg + 1.0e-9 * u.deg for s in separations)
    assert len({s.deg for s in separations}) == 4
    # Equivalent units must give identical draws.
    arcminutes = list(
        itertools.islice(
            camera.generate_observations(
                dither=6.0 * u.arcmin, pointing=POINTING, rotation=ROTATION, rng=np.random.default_rng(3)
            ),
            4,
        )
    )
    for i, (one, two) in enumerate(zip(dithered, arcminutes, strict=True)):
        assert_values_equal(
            one.tracking_radec, two.tracking_radec, atol=1.0e-12 * u.deg, label=f"dithered {i}"
        )
    drawn = set()
    for seed in range(12):
        run = list(
            itertools.islice(
                camera.generate_observations(
                    pointing=POINTING, rotation=ROTATION, rng=np.random.default_rng(seed)
                ),
                3,
            )
        )
        assert len({o.physical_filter for o in run}) == 1
        drawn.add(run[0].physical_filter)
    assert drawn <= set(camera.physical_filters)
    assert len(drawn) > 1


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"time_jitter": 2.0 * u.s, "pointing": POINTING, "rotation": ROTATION}, "jitter"),
        ({"dither": 0.1 * u.deg, "pointing": POINTING, "rotation": ROTATION}, "dither"),
        ({"rotation": ROTATION}, "pointing"),
        ({"pointing": POINTING}, "rotation"),
    ],
)
def test_rng_required(kwargs: dict[str, Any], expected: str) -> None:
    """Test that various argument combinations for `TestCamera.build` require
    ``rng``.
    """
    camera = _Design().build()
    with pytest.raises(TypeError, match=expected):
        next(camera.generate_observations(**kwargs))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_detector_rows": 1}, "at least 2"),
        ({"n_detector_rows": 30}, "at most 25"),
        ({"n_detector_cols": 27}, "at most 26"),
        ({"detector_shapes": {}, "wfs_physical_type": None}, "at least one"),
        ({"detector_shapes": _THREE_TYPES}, "never appear"),
        ({"wfs_physical_type": "nope"}, "not one of the detector_shapes"),
        ({"pixel_size": 0.5 * u.deg}, "length units"),
        ({"detector_gap": 0.0 * u.mm}, "positive"),
    ],
)
def test_build_validation(kwargs: dict[str, Any], message: str) -> None:
    """Test TestCamera.build's bad-argument failure modes."""
    with pytest.raises(ValueError, match=message):
        TestCamera.build(**kwargs)


def test_records() -> None:
    """Test that exposure and visit dimension records describe the same=
    observation the camera and the metadata do, with ``day_obs`` rolled over
    by the observing-day offset.
    """
    camera = _Design().build()
    observation = _one_observation(camera)
    group, day_obs, exposure = camera.make_exposure_records(observation)
    assert group.definition.name == "group"
    assert group.name == observation.exposure_group
    assert day_obs.definition.name == "day_obs"
    assert day_obs.id == 20231231  # the exposure starts 2024-01-01T00:00 TAI
    assert day_obs.timespan is not None
    assert exposure.definition.name == "exposure"
    assert exposure.obs_id == observation.observation_id
    assert exposure.physical_filter == observation.physical_filter
    # The exposure_time field is the requested exposure time while the timespan
    # carries the full duration.
    assert_values_equal(exposure.exposure_time, 30.0)
    assert_values_equal(exposure.timespan.end - exposure.timespan.begin, 30.0 * u.s, atol=1e-12 * u.s)
    assert_values_equal(exposure.tracking_ra, POINTING.icrs.ra.deg)
    assert_values_equal(exposure.tracking_dec, POINTING.icrs.dec.deg)
    assert_values_equal(exposure.sky_angle, ROTATION.to_value(u.deg))
    # Check that day_obs rolls over correctly.
    just_before = astropy.time.Time("2024-03-01T11:59:59", scale="tai")
    assert _one_observation(camera, start=just_before).observing_day == 20240229
    midnight = TestCamera.build(observing_day_offset=0.0 * u.s)
    assert _one_observation(midnight, start=just_before).observing_day == 20240301
    projections = camera.make_sky_projections(observation)
    records = camera.make_visit_records(observation, projections)
    by_element: dict[str, list[Any]] = collections.defaultdict(list)
    for record in records:
        by_element[record.definition.name].append(record)
    assert sorted(by_element) == [
        "visit",
        "visit_definition",
        "visit_detector_region",
        "visit_system",
        "visit_system_membership",
    ]
    visit = by_element["visit"][0]
    assert visit.id == observation.visit_id
    assert visit.name == observation.observation_id
    assert visit.physical_filter == observation.physical_filter
    assert_values_equal(visit.exposure_time, 30.0)
    # The detectors surround the optical axis, so the pointing lands inside
    # the convex hull of the visit region.
    assert visit.region.contains(_unit_vector(POINTING))
    definition = by_element["visit_definition"][0]
    assert definition.visit == visit.id
    assert definition.exposure == observation.exposure_id
    membership = by_element["visit_system_membership"][0]
    assert membership.visit_system == by_element["visit_system"][0].id
    regions = by_element["visit_detector_region"]
    assert {r.detector for r in regions} == set(camera.detectors)
    for region_record in regions:
        assert region_record.visit == visit.id
        detector = camera.detectors[region_record.detector]
        projection = projections[region_record.detector]
        center_sky = projection.pixel_to_sky(detector.bbox.center)
        assert region_record.region.contains(_unit_vector(center_sky))
        # Regions cover whole pixels, so they reach past the extreme pixel
        # centers but not past the edges of the pixels those centers name.
        for margin, expected in ((0.4, True), (0.6, False)):
            edge_sky = projection.pixel_to_sky(
                XY(x=float(detector.bbox.max.x) + margin, y=float(detector.bbox.max.y) + margin)
            )
            assert region_record.region.contains(_unit_vector(edge_sky)) is expected, (
                f"detector {region_record.detector} corner +{margin} px"
            )


def test_butler_dimension_records() -> None:
    """Test that dimension record insertion happens in an order consistent
    with butler foreign key constraints.
    """
    design = _Design(n_rows=3, n_cols=4)
    camera = design.build()
    observation_iter = camera.generate_observations(rng=np.random.default_rng(7))
    # Registry-only: an in-memory SQLite database with a NullDatastore, from
    # daf_butler's own test utilities.  Nothing here touches a datastore.
    with create_populated_sqlite_registry() as butler:
        camera.register(butler)
        camera.register(butler)  # idempotent
        batch1: list[DimensionRecord] = []
        for observation in itertools.islice(observation_iter, 3):
            batch1.extend(camera.make_exposure_records(observation))
            batch1.extend(camera.make_visit_records(observation, camera.make_sky_projections(observation)))
        camera.insert_dimension_records(butler, batch1)
        camera.register(butler)  # still idempotent after inserting
        batch2: list[DimensionRecord] = []
        for observation in itertools.islice(observation_iter, 2):
            batch2.extend(camera.make_exposure_records(observation))
            batch2.extend(camera.make_visit_records(observation, camera.make_sky_projections(observation)))
        camera.insert_dimension_records(butler, batch2)
        # Just check that we get the expected counts and that dimension
        # relationships are satisfied (by querying for related dimensions
        # together); everything else is butler's responsibility.
        assert len(butler.query_data_ids(["visit", "exposure"])) == 5
        assert len(butler.query_dimension_records("visit_detector_region")) == len(camera.detectors) * 5
