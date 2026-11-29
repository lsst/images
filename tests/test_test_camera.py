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

import itertools
import tempfile
from typing import Any

import astropy.time
import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord

import lsst.sphgeom
from lsst.daf.butler import Butler
from lsst.images import YX
from lsst.images.cameras import DetectorType
from lsst.images.tests import assert_values_equal
from lsst.images.tests.camera import TestCamera

POINTING = SkyCoord(ra=10.0 * u.deg, dec=+30.0 * u.deg, frame="icrs")
ROTATION = 40.0 * u.deg


def _unit_vector(sky_coord: SkyCoord) -> lsst.sphgeom.UnitVector3d:
    icrs = sky_coord.icrs
    ra = icrs.ra.radian
    dec = icrs.dec.radian
    return lsst.sphgeom.UnitVector3d(
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    )


def _one_observation(camera: TestCamera, **kwargs):
    observations = camera.generate_observations(pointing=POINTING, rotation=ROTATION, **kwargs)
    return next(observations)


def test_build_defaults() -> None:
    """Test that TestCamera.build's result has the expected attributes."""
    camera = TestCamera.build()
    assert camera.name == "Cam1"
    assert camera.physical_filters == {"Cam1-G": "g", "Cam1-R1": "r", "Cam1-R2": "r"}
    assert camera.observing_day_offset == 12.0 * u.h
    assert sorted(camera.detectors) == [1, 2, 3, 4]
    assert {d.id: d.name for d in camera.detectors.values()} == {1: "Aa", 2: "Ab", 3: "Ba", 4: "Bb"}
    assert camera.detectors[4].type is DetectorType.WAVEFRONT
    assert all(d.type is DetectorType.SCIENCE for d in camera.detectors.values() if d.id != 4)
    for detector in camera.detectors.values():
        assert detector.bbox == camera.frames.detector(detector.id).bbox
        assert len(detector.amplifiers) == 1


@pytest.mark.parametrize("has_parity_flip", [False, True])
def test_build_plate_scale_and_parity(has_parity_flip: bool) -> None:
    """Test that the plate_scale parameter to TestCamera.build produces
    the expected linearized transform.
    """
    pixel_scale = 0.2 * u.arcsec
    camera = TestCamera.build(has_parity_flip=has_parity_flip)
    step = 0.5
    for detector in camera.detectors.values():
        center = detector.bbox.center
        # The Jacobian of pixels -> field angle is the plate scale in
        # radian/pixel, computed far from pixel boundaries.
        x0 = float(center.x)
        y0 = float(center.y)
        base = detector.to_field_angle.apply_forward(YX(y=y0, x=x0))
        plus_x = detector.to_field_angle.apply_forward(YX(y=y0, x=x0 + step))
        plus_y = detector.to_field_angle.apply_forward(YX(y=y0 + step, x=x0))
        jacobian = np.array(
            [
                [(plus_x.x - base.x) / step, (plus_y.x - base.x) / step],
                [(plus_x.y - base.y) / step, (plus_y.y - base.y) / step],
            ]
        )
        scale = pixel_scale.to_value(u.radian)
        expected = scale * np.eye(2)
        if has_parity_flip:
            expected = scale * np.array([[-1.0, 0.0], [0.0, 1.0]])
        np.testing.assert_allclose(jacobian, expected, rtol=1e-6, atol=1e-12)


def test_build_nondefault_geometry() -> None:
    """Test various geometry override kwargs to TestCamera.build."""
    camera = TestCamera.build(
        pixel_scale=0.5 * u.arcsec,
        pixel_size=0.015 * u.mm,
        shape=YX(y=32, x=64),
        detector_gap=3.0 * u.mm,
    )
    detector = camera.detectors[1]
    assert detector.bbox.shape == YX(y=32, x=64)
    assert detector.pixel_size == pytest.approx(0.015)
    step = 0.5
    base = detector.to_field_angle.apply_forward(YX(y=16.0, x=32.0))
    plus_x = detector.to_field_angle.apply_forward(YX(y=16.0, x=32.5))
    scale = (plus_x.x - base.x) / step
    assert scale == pytest.approx((0.5 * u.arcsec).to_value(u.radian), rel=1e-6)
    # Detectors do not overlap: centers are separated by more than the
    # detector width.
    fp1 = camera.detectors[1].to_focal_plane.apply_forward(YX(y=15.5, x=31.5))
    fp2 = camera.detectors[2].to_focal_plane.apply_forward(YX(y=15.5, x=31.5))
    assert fp2.x - fp1.x > 64 * 0.015


def test_make_sky_projection_fits_wcs() -> None:
    """Test that make_sky_projection produces a valid FITS WCS, since the
    FOCAL_PLANE->FIELD_ANGLE transform is TAN and FOCAL_PLANE->PIXELS is
    affine.
    """
    camera = TestCamera.build()
    observation = _one_observation(camera)
    projection = camera.make_sky_projections(observation)[1]
    wcs = projection.as_fits_wcs(camera.detectors[1].bbox)
    center = camera.detectors[1].bbox.center
    # Detector 1's center is (128 px * 0.01 mm + 1.0 mm gap) / 2 = 1.14 mm
    # off the optical axis: 22.8 arcsec, which is 114 pixels at 0.2"/px.
    offset_pixels_x = (128 * 0.01 + 1.0) / 2 / 0.01
    offset_pixels_y = (120 * 0.01 + 1.0) / 2 / 0.01
    assert wcs.wcs.crpix[0] == pytest.approx(center.x + 1 + offset_pixels_x, abs=1.0)
    assert wcs.wcs.crpix[1] == pytest.approx(center.y + 1 + offset_pixels_y, abs=1.0)


@pytest.mark.parametrize(("has_parity_flip", "x_axis_angle"), [(False, 90.0), (True, -90.0)])
def test_sky_angle_is_the_position_angle_of_the_y_axis(has_parity_flip: bool, x_axis_angle: float) -> None:
    """The rotation is the position angle of the detector's y axis
    measured from North toward East, which is the sense of ``orientation``
    in ``lsst.afw.geom.makeSkyWcs`` and of the ``sky_angle`` field of the
    ``exposure`` dimension record.  The x axis lies a quarter turn further
    along in the same direction, or a quarter turn back in a flipped camera.
    """
    camera = TestCamera.build(has_parity_flip=has_parity_flip)
    observation = _one_observation(camera)
    rotation = observation.boresight_rotation_angle.to(u.deg)
    projection = camera.make_sky_projections(observation)[1]
    # Sample along the pixel column and row that carry the optical axis.
    # Those are great circles through the pointing, so the position angle
    # measured from their intersection is the rotation itself rather than a
    # locally converged approximation of it.  Each detector sits ~114 pixels
    # off the optical axis, so that intersection is outside its bounding box.
    axis_pixel = camera.frames[camera.frames.field_angle(), camera.frames.detector(1)].apply_forward(
        YX(y=0.0, x=0.0)
    )
    origin = projection.pixel_to_sky(YX(x=axis_pixel.x, y=axis_pixel.y))
    step = 32.0
    assert_values_equal(
        origin.position_angle(projection.pixel_to_sky(YX(x=axis_pixel.x, y=axis_pixel.y + step))).to(u.deg),
        rotation,
        atol=1.0e-6 * u.deg,
        wrap_angles=True,
        label="y axis",
    )
    assert_values_equal(
        origin.position_angle(projection.pixel_to_sky(YX(x=axis_pixel.x + step, y=axis_pixel.y))).to(u.deg),
        rotation + x_axis_angle * u.deg,
        atol=1.0e-6 * u.deg,
        wrap_angles=True,
        label="x axis",
    )


def test_detectors_land_in_the_designed_pattern() -> None:
    """Each detector's center lands where the design puts it: the field angle
    of a detector center is its focal-plane offset from the optical axis,
    rotated to the observation's sky angle and projected gnomonically about
    the pointing.
    """
    pixel_scale = 0.2 * u.arcsec
    pixel_size = 0.01 * u.mm
    shape = YX(y=120, x=128)
    detector_gap = 1.0 * u.mm
    camera = TestCamera.build(
        pixel_scale=pixel_scale,
        pixel_size=pixel_size,
        shape=shape,
        detector_gap=detector_gap,
    )
    observation = _one_observation(camera)
    projections = camera.make_sky_projections(observation)
    quadrants = {1: (-1.0, -1.0), 2: (1.0, -1.0), 3: (-1.0, 1.0), 4: (1.0, 1.0)}
    centers = {
        detector_id: projections[detector_id].pixel_to_sky(
            YX(
                x=float(camera.detectors[detector_id].bbox.center.x),
                y=float(camera.detectors[detector_id].bbox.center.y),
            )
        )
        for detector_id in quadrants
    }
    plate_scale = (pixel_scale / pixel_size).to_value(u.radian / u.mm)
    # A detector center sits half a detector-plus-gap from the optical axis.
    spread_x = ((shape.x * pixel_size + detector_gap) / 2.0).to_value(u.mm) * plate_scale
    spread_y = ((shape.y * pixel_size + detector_gap) / 2.0).to_value(u.mm) * plate_scale
    for detector_id, (sign_x, sign_y) in quadrants.items():
        field_angle_x = sign_x * spread_x
        field_angle_y = sign_y * spread_y
        expected = POINTING.directional_offset_by(
            ROTATION + np.arctan2(field_angle_x, field_angle_y) * u.rad,
            np.arctan(np.hypot(field_angle_x, field_angle_y)) * u.rad,
        )
        assert_values_equal(
            centers[detector_id], expected, atol=1.0e-7 * u.deg, label=f"detector {detector_id}"
        )
    # Center-to-center spacing is one detector width plus one gap.
    assert centers[1].separation(centers[2]).to_value(u.arcsec) == pytest.approx(45.6, abs=1.0e-4)


def test_timing() -> None:
    """Test that the times produced by generate_observations match its
    documentation.
    """
    camera = TestCamera.build()
    requested = 30.0 * u.s
    shutter = 1.0 * u.s
    gap = 5.0 * u.s
    start = astropy.time.Time("2024-06-01T06:00:00", scale="tai")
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
    spacing = (requested + 2 * shutter + gap).to(u.s)
    for i, observation in enumerate(observations):
        assert observation.exposure_id == i + 1
        assert observation.visit_id == i + 1
        assert observation.datetime_begin == start + i * astropy.time.TimeDelta(spacing)
        duration = (observation.datetime_end - observation.datetime_begin).to_value(u.s)
        assert duration == pytest.approx(30.0)
        assert observation.exposure_time.to_value(u.s) == pytest.approx(30.0)
        assert observation.exposure_time_requested.to_value(u.s) == pytest.approx(30.0)
        assert observation.observation_type == "science"
        assert observation.physical_filter == "Cam1-G"


def test_jitter_keeps_spacing() -> None:
    """Test that adding jitter to exposure times keeps start timestamp
    offsets regular.
    """
    camera = TestCamera.build()
    rng = np.random.default_rng(42)
    observations = list(
        itertools.islice(
            camera.generate_observations(
                time_jitter=2.0 * u.s,
                pointing=POINTING,
                rotation=ROTATION,
                rng=rng,
            ),
            5,
        )
    )
    begins = [o.datetime_begin for o in observations]
    spacings = {round((b2 - b1).sec, 6) for b1, b2 in zip(begins, begins[1:])}
    assert spacings == {30.0 + 2 * 1.0 + 5.0}
    durations = {round((o.datetime_end - o.datetime_begin).sec, 6) for o in observations}
    assert len(durations) == 5  # jitter made every exposure a different length
    assert all(abs(d - 30.0) < 8.0 for d in durations)  # 2 s jitter, 5 draws


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"time_jitter": 2.0 * u.s, "pointing": POINTING, "rotation": ROTATION}, "jitter"),
        ({"dither": 0.1 * u.deg, "pointing": POINTING, "rotation": ROTATION}, "dither"),
        ({"rotation": ROTATION}, "pointing"),
        ({"pointing": POINTING}, "rotation"),
    ],
)
def test_rng_required_for_every_drawn_output(kwargs: dict[str, Any], expected: str) -> None:
    """Test that when various arguments aren't provided ``rng`` is required."""
    camera = TestCamera.build()
    with pytest.raises(TypeError, match=expected):
        next(camera.generate_observations(**kwargs))


def test_iterator_termination() -> None:
    """Test that generate_observations terminates as documented."""
    camera = TestCamera.build()
    pointings = iter([POINTING, POINTING, POINTING])
    observations = list(camera.generate_observations(pointing=pointings, rotation=ROTATION))
    assert len(observations) == 3
    rotations = iter([0.0 * u.deg, 90.0 * u.deg])
    observations = list(camera.generate_observations(pointing=POINTING, rotation=rotations))
    assert len(observations) == 2
    endless = camera.generate_observations(pointing=POINTING, rotation=ROTATION)
    assert len(list(itertools.islice(endless, 6))) == 6


def test_filter_selection() -> None:
    """Test that the physical_filter returned by generate_observations is
    selected as documented.
    """
    camera = TestCamera.build()
    observation = _one_observation(camera)
    assert observation.physical_filter == "Cam1-G"  # first entry without an rng
    # One filter is drawn per generate_observations call and used for the
    # whole run, so vary the seed to exercise the draw.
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
    assert len(drawn) > 1  # the rng actually selects among the filters


def test_dither() -> None:
    """Test observation dithering by `generate_observations`."""
    camera = TestCamera.build()
    rng = np.random.default_rng(3)
    observations = list(
        itertools.islice(
            camera.generate_observations(pointing=POINTING, dither=0.1 * u.deg, rotation=ROTATION, rng=rng),
            4,
        )
    )
    separations = [POINTING.separation(o.tracking_radec) for o in observations]
    assert all(0.0 * u.deg <= s <= 0.1 * u.deg + 1e-9 * u.deg for s in separations)
    assert len({s.deg for s in separations}) == 4


def test_observing_day_boundary() -> None:
    """Test that generate_observations sets observing_day correctly."""
    camera = TestCamera.build()
    just_before = astropy.time.Time("2024-03-01T11:59:59", scale="tai")
    observation = _one_observation(camera, start=just_before)
    assert observation.observing_day == 20240229  # noon-to-noon boundary
    just_after = astropy.time.Time("2024-03-01T12:00:00", scale="tai")
    observation = _one_observation(camera, start=just_after)
    assert observation.observing_day == 20240301
    midnight_camera = TestCamera.build(observing_day_offset=0.0 * u.s)
    observation = _one_observation(midnight_camera, start=just_before)
    assert observation.observing_day == 20240301


def test_exposure_records() -> None:
    """Test creation of exposure records."""
    camera = TestCamera.build()
    observation = _one_observation(camera)
    group, day_obs, exposure = camera.make_exposure_records(observation)
    assert group.definition.name == "group"
    assert group.name == observation.exposure_group
    assert day_obs.definition.name == "day_obs"
    assert day_obs.id == 20231231  # exposure starts 2024-01-01T00:00 TAI
    assert day_obs.timespan is not None
    assert exposure.definition.name == "exposure"
    assert exposure.obs_id == observation.observation_id
    # The record carries the requested exposure time; the timespan
    # carries the actual duration.
    assert exposure.exposure_time == pytest.approx(30.0)
    assert (exposure.timespan.end - exposure.timespan.begin).to_value(u.s) == pytest.approx(30.0)
    assert exposure.tracking_ra == pytest.approx(POINTING.icrs.ra.deg)
    assert exposure.tracking_dec == pytest.approx(POINTING.icrs.dec.deg)
    assert exposure.sky_angle == pytest.approx(ROTATION.to_value(u.deg))
    assert exposure.observation_type == "science"
    assert exposure.group == observation.exposure_group


def test_visit_records() -> None:
    """Test creation of visit records."""
    camera = TestCamera.build()
    observation = _one_observation(camera)
    projections = camera.make_sky_projections(observation)
    records = camera.make_visit_records(observation, projections)
    by_element: dict[str, list] = {}
    for record in records:
        by_element.setdefault(record.definition.name, []).append(record)
    assert sorted(by_element) == [
        "visit",
        "visit_definition",
        "visit_detector_region",
        "visit_system",
        "visit_system_membership",
    ]
    assert len(by_element["visit_detector_region"]) == 4
    visit = by_element["visit"][0]
    assert visit.id == observation.visit_id
    assert visit.name == observation.observation_id
    assert visit.physical_filter == observation.physical_filter
    assert visit.exposure_time == pytest.approx(30.0)
    # The four detectors surround the optical axis, so the boresight
    # lands inside the union's convex hull.
    assert visit.region.contains(_unit_vector(POINTING))
    definition = by_element["visit_definition"][0]
    assert definition.visit == visit.id
    assert definition.exposure == observation.exposure_id
    membership = by_element["visit_system_membership"][0]
    assert membership.visit_system == by_element["visit_system"][0].id
    for region_record in by_element["visit_detector_region"]:
        assert region_record.visit == visit.id
        center_pixel = YX(
            y=float(camera.detectors[region_record.detector].bbox.center.y),
            x=float(camera.detectors[region_record.detector].bbox.center.x),
        )
        center_sky = projections[region_record.detector].pixel_to_sky(center_pixel)
        assert region_record.region.contains(_unit_vector(center_sky))


def test_insert_into_butler() -> None:
    """Test that dimension records can be inserted into the butler."""
    camera = TestCamera.build()
    observations = list(itertools.islice(camera.generate_observations(rng=np.random.default_rng(7)), 3))
    with tempfile.TemporaryDirectory() as tmpdir:
        butler = Butler(Butler.makeRepo(f"{tmpdir}/repo"), run="test/run", collections=["test/run"])
        camera.register(butler)
        camera.register(butler)  # idempotent
        registry = butler.registry
        for observation in observations:
            for record in camera.make_exposure_records(observation):
                registry.syncDimensionData(record.definition.name, record)
            projections = camera.make_sky_projections(observation)
            for record in camera.make_visit_records(observation, projections):
                registry.syncDimensionData(record.definition.name, record)
        for i, observation in enumerate(observations, start=1):
            data_id = registry.expandDataId({"instrument": camera.name, "exposure": i, "detector": 1})
            assert data_id["day_obs"] == observation.observing_day
            assert data_id["physical_filter"] == observation.physical_filter
            assert data_id["band"] == camera.physical_filters[observation.physical_filter]
            # visit_definition links visits to exposures only through a
            # join record, which expandDataId does not traverse.
            rows = list(
                registry.queryDataIds(
                    ["exposure", "detector"],
                    dataId={"instrument": camera.name, "visit": i},
                ).expanded()
            )
            assert {row["exposure"] for row in rows} == {i}
            assert {row["detector"] for row in rows} == {1, 2, 3, 4}
        camera.register(butler)  # still idempotent after insert
