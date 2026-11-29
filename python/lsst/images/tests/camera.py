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

__all__ = ("TestCamera",)

import collections
import dataclasses
import itertools
from collections.abc import Iterable, Iterator, Mapping

import astropy.time
import astropy.units as u
import astropy.wcs
import numpy as np
from astro_metadata_translator import ObservationInfo
from astropy.coordinates import Angle, SkyCoord

import lsst.sphgeom
from lsst.daf.butler import Butler, DimensionRecord, DimensionUniverse, Registry, Timespan
from lsst.utils.introspection import get_full_type_name

from .._geom import XY, YX, Box
from .._transforms import (
    DetectorFrame,
    FieldAngleFrame,
    FocalPlaneFrame,
    SkyProjection,
    Transform,
)
from ..cameras import (
    Amplifier,
    CameraFrameSet,
    Detector,
    DetectorAttributes,
    DetectorType,
    Orientation,
    ReadoutCorner,
)

_VISIT_SYSTEM_ONE_TO_ONE = 0  # duplicates a value in obs_base, which we don't want to depened on here.

#: (focal plane x sign, focal plane y sign) per detector ID, placing detector 1
#: at the bottom left and increasing row-major.
_DETECTOR_QUADRANTS = {1: (-1.0, -1.0), 2: (1.0, -1.0), 3: (-1.0, 1.0), 4: (1.0, 1.0)}


def _as_timedelta(value: astropy.time.TimeDelta | u.Quantity) -> astropy.time.TimeDelta:
    if isinstance(value, astropy.time.TimeDelta):
        return value
    return astropy.time.TimeDelta(value.to_value(u.s), format="sec", scale="tai")


def _observing_day(begin: astropy.time.Time, offset: astropy.time.TimeDelta) -> int:
    """Integer YYYYMMDD observing day, following the
    `astro_metadata_translator` convention of naming a day by its start time
    minus the roll-over offset.
    """
    return int((begin.tai - offset).datetime.strftime("%Y%m%d"))


@dataclasses.dataclass
class TestCamera:
    """A test helper that holds a synthetic camera definition and uses it
    to generate observations.

    Notes
    -----
    This camera has four equally-sized approximately-square detectors (2x2),
    with the last detector ID a wavefront sensor.

    It is broadly consistent with the dimension records in
    `lsst.daf.butler.tests.registry_data`, with the details of the geometry
    different (because the butler test data was generated first, and
    did not use a camera model).
    """

    # The name starts with "Test", so tell pytest not to collect this as a
    # test class when a test module imports it.
    __test__ = False

    name: str
    """Name of the instrument.

    This is used for the butler 'instrument' in all dimension records.
    """

    frames: CameraFrameSet
    """Coordinate transforms between various frames."""

    detectors: dict[int, Detector] = dataclasses.field(default_factory=dict)
    """A mapping from detector ID to the definition of that detector."""

    physical_filters: dict[str, str] = dataclasses.field(default_factory=dict)
    """A mapping from physical filter name to the corresponding band."""

    observing_day_offset: u.Quantity = 12.0 * u.h
    """Offset used to determine the ``day_obs`` roll-over boundary.

    Exposures beginning within this many hours after 00:00 TAI are assigned
    to the previous observing day.
    """

    observation_id_limit: int = 1024
    """One past the maximum value for exposure and visit IDs."""

    @staticmethod
    def build(
        *,
        pixel_scale: u.Quantity = 0.2 * u.arcsec,
        name: str = "Cam1",
        has_parity_flip: bool = False,
        bands: Iterable[str] = ("g", "r", "r"),
        pixel_size: u.Quantity = 0.01 * u.mm,
        shape: YX[int] = YX(y=120, x=128),
        detector_gap: u.Quantity = 1.0 * u.mm,
        observing_day_offset: u.Quantity = 12.0 * u.h,
        observation_id_limit: int = 1024,
    ) -> TestCamera:
        """Build the test helper.

        Parameters
        ----------
        pixel_scale
            Pixel scale on the sky (angular units) at the center of the
            focal plane.
        name
            Instrument name used in butler dimension records.
        has_parity_flip
            Whether the camera geometry includes an x-axis flip between the
            FOCAL_PLANE and FIELD_ANGLE coordinate systems.
        bands
            Band names used to generate physical filters.  Physical filter
            names have the form "{name}-{band.upper()}{n}", where ``n`` is
            a counter (starting at ``1``) used only for bands that appear more
            than once.
        pixel_size
            Nominal pixel size (assumed square) in the focal plane.  The
            camera's effective focal length is derived from this and
            ``pixel_scale`` so that the two always agree.
        shape
            Shape (y then x) of each detector in pixels.
        detector_gap
            Gap between adjacent detectors in the focal plane.
        observing_day_offset
            Offset applied to the ``day_obs`` roll-over boundary; see
            `TestCamera.observing_day_offset`.
        observation_id_limit
            Upper bound on exposure and visit IDs; see
            `TestCamera.observation_id_limit`.

        Returns
        -------
        camera : `TestCamera`
            The populated test helper.
        """
        bbox = Box.from_shape(shape)
        pixel_reference = bbox.center
        fp_reference_base = XY(
            x=(shape.x * pixel_size + detector_gap) / 2.0,
            y=(shape.y * pixel_size + detector_gap) / 2.0,
        )

        fp_to_fa_wcs = astropy.wcs.WCS(naxis=2)
        fp_to_fa_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        fp_to_fa_wcs.wcs.crval = [0.0, 0.0]
        fp_to_fa_wcs.wcs.crpix = [1.0, 1.0]
        fp_x_sign = -1.0 if has_parity_flip else 1.0
        fp_to_fa_wcs.wcs.cd = (pixel_scale / pixel_size).to_value(u.deg / u.mm) * np.array(
            [[fp_x_sign, 0.0], [0.0, 1.0]]
        )
        focal_plane = FocalPlaneFrame(instrument=name, unit=u.Unit("mm"))
        field_angle = FieldAngleFrame(instrument=name)
        focal_plane_to_field_angle = Transform.from_fits_wcs(fp_to_fa_wcs, focal_plane, field_angle)

        detector_transforms: dict[int, Transform[DetectorFrame, FocalPlaneFrame]] = {}
        for detector_id, (sign_x, sign_y) in _DETECTOR_QUADRANTS.items():
            matrix = np.eye(3)
            matrix[:2, :2] = pixel_size.to_value(u.mm) * np.eye(2)
            matrix[0, 2] = (sign_x * fp_reference_base.x - pixel_size * pixel_reference.x).to_value(u.mm)
            matrix[1, 2] = (sign_y * fp_reference_base.y - pixel_size * pixel_reference.y).to_value(u.mm)
            detector_transforms[detector_id] = Transform.affine(
                DetectorFrame(instrument=name, detector=detector_id, bbox=bbox),
                focal_plane,
                matrix,
            )
        frames = CameraFrameSet.from_transforms(
            name,
            focal_plane_unit="mm",
            focal_plane_to_field_angle=focal_plane_to_field_angle,
            detector_transforms=detector_transforms,
        )

        detectors: dict[int, Detector] = {}
        for detector_id, (sign_x, sign_y) in _DETECTOR_QUADRANTS.items():
            raft = "A" if detector_id <= 2 else "B"
            name_in_raft = "a" if detector_id in (1, 3) else "b"
            full_name = f"{raft}{name_in_raft}"
            detector_type = (
                DetectorType.WAVEFRONT if detector_id == max(_DETECTOR_QUADRANTS) else DetectorType.SCIENCE
            )
            attributes = DetectorAttributes(
                name=full_name,
                id=detector_id,
                type=detector_type,
                serial=str(detector_id),
                bbox=bbox,
                orientation=Orientation(
                    focal_plane_x=sign_x * fp_reference_base.x.to_value(u.mm),
                    focal_plane_y=sign_y * fp_reference_base.y.to_value(u.mm),
                    focal_plane_z=0.0,
                    pixel_reference_x=pixel_reference.x,
                    pixel_reference_y=pixel_reference.y,
                ),
                pixel_size=pixel_size.to_value(u.mm),
                physical_type="test",
            )
            amplifier = Amplifier(name=f"{full_name}-A", bbox=bbox, readout_corner=ReadoutCorner.LL)
            detectors[detector_id] = Detector(attributes, [amplifier], frames)

        band_list = list(bands)
        band_counts = collections.Counter(band_list)
        band_seen: collections.Counter[str] = collections.Counter()
        physical_filters: dict[str, str] = {}
        for band in band_list:
            band_seen[band] += 1
            counter = str(band_seen[band]) if band_counts[band] > 1 else ""
            physical_filters[f"{name}-{band.upper()}{counter}"] = band

        return TestCamera(
            name=name,
            frames=frames,
            detectors=detectors,
            physical_filters=physical_filters,
            observing_day_offset=observing_day_offset,
            observation_id_limit=observation_id_limit,
        )

    def generate_observations(
        self,
        *,
        physical_filter: str | None = None,
        start: astropy.time.Time | None = None,
        requested_duration: astropy.time.TimeDelta | u.Quantity = 30.0 * u.s,
        shutter_duration: astropy.time.TimeDelta | u.Quantity = 1.0 * u.s,
        gap_duration: astropy.time.TimeDelta | u.Quantity = 5.0 * u.s,
        time_jitter: astropy.time.TimeDelta | u.Quantity = 0.0 * u.s,
        pointing: SkyCoord | Iterator[SkyCoord] | None = None,
        dither: u.Quantity = 0.0 * u.deg,
        rotation: u.Quantity | Iterator[u.Quantity] | None = None,
        rng: np.random.Generator | None = None,
    ) -> Iterator[ObservationInfo]:
        """Generate observations from the synthetic camera.

        Parameters
        ----------
        physical_filter
            Name of the physical filter for the observations.  A single filter
            is selected from `physical_filters` if not provided (at random if
            ``rng`` is provided; the first entry otherwise).
        start
            Start time for the first observation.
        requested_duration
            Nominal exposure time of all exposures.
        shutter_duration
            Time for every shutter open/close (some observation time fields
            include this, while others do not).
        gap_duration
            Time between exposures, not including the shutter open/close time.
        time_jitter
            Scaling (on a random normal variable) for the difference between
            the requested and actual exposure time.
        pointing
            Nominal boresight pointing or pointings on the sky.  Drawn
            randomly (once) if not provided.
        dither
            Maximum random dither.  Actual pointings are generated by drawing
            a uniform random distance from the nominal pointing (scaled by
            ``dither``) along with a random direction.
        rotation
            Orientation angle of the observations on the sky, as the angle of
            the y-axis of the FIELD_ANGLE coordinate system measured North to
            East.  Drawn randomly (each observation) if not provided.
        rng
            Random number generator.  Must be provided if any parameters are
            not fully determined.

        Returns
        -------
        observations : `collections.abc.Iterator` [ `~ObservationInfo` ]
            Iterator over the generated observation metadata.

        Notes
        -----
        The distance between exposure start times is always
        ``requested_duration + shutter_duration*2 + gap_duration``; jitter is
        not included so the spacing doesn't changing.

        The number of observations generated is set by zip-iteration over
        ``pointing`` and ``rotation`` unless both are scalar-valued, in which
        case the returned iterator does not terminate.
        """
        requested = _as_timedelta(requested_duration)
        shutter = _as_timedelta(shutter_duration)
        gap = _as_timedelta(gap_duration)
        jitter = _as_timedelta(time_jitter)
        offset = _as_timedelta(self.observing_day_offset)
        spacing = requested + shutter + shutter + gap

        if jitter.to_value(u.s) != 0.0 and rng is None:
            raise TypeError("'rng' must be provided if 'jitter' is not zero.")

        if dither.to_value(u.deg) != 0.0 and rng is None:
            raise TypeError("'rng' must be provided if 'dither' is not zero.")

        if physical_filter is None:
            filter_names = list(self.physical_filters)
            physical_filter = str(rng.choice(filter_names)) if rng is not None else filter_names[0]

        if pointing is None:
            if rng is None:
                raise TypeError("'rng' must be provided if 'pointing' is not.")
            declination = np.arcsin(rng.uniform(-1.0, 1.0))
            right_ascension = rng.uniform(0.0, 2.0 * np.pi)
            pointings: Iterator[SkyCoord] = itertools.repeat(
                SkyCoord(right_ascension, declination, unit="rad", frame="icrs")
            )
        elif isinstance(pointing, SkyCoord):
            pointings = itertools.repeat(pointing)
        else:
            pointings = iter(pointing)
        if rotation is None:
            if rng is None:
                raise TypeError("'rng' must be provided if 'rotation' is not.")
            rotations: Iterator[u.Quantity] = (
                Angle(rng.uniform(0.0, 2.0 * np.pi), "rad") for _ in itertools.count()
            )
        elif isinstance(rotation, u.Quantity):
            rotations = itertools.repeat(rotation)
        else:
            rotations = iter(rotation)

        if start is None:
            start = astropy.time.Time("2024-01-01T00:00:00", scale="tai")

        for exposure_id, (nominal, angle) in enumerate(zip(pointings, rotations), start=1):
            begin = start + spacing * (exposure_id - 1)
            actual = requested
            if jitter.to_value(u.s):
                assert rng is not None, "Guaranteed at the top of this function."
                actual += rng.normal() * jitter
            if dither.to_value(u.deg) != 0.0:
                assert rng is not None, "Guaranteed at the top of this function."
                distance = Angle(dither * np.sqrt(rng.uniform()), "deg")
                nominal = nominal.directional_offset_by(
                    position_angle=Angle(rng.uniform(0.0, 2.0 * np.pi), "rad"),
                    separation=distance,
                )
            end = begin + actual
            yield ObservationInfo(
                instrument=self.name,
                exposure_id=exposure_id,
                visit_id=exposure_id,
                observation_id=f"{self.name}_{exposure_id:08d}",
                exposure_group=f"{exposure_id}",
                physical_filter=physical_filter,
                observation_type="science",
                exposure_time=actual.to(u.s),
                exposure_time_requested=requested.to(u.s),
                dark_time=0.0 * u.s,
                datetime_begin=begin,
                datetime_end=end,
                tracking_radec=nominal,
                boresight_rotation_angle=Angle(angle),
                boresight_rotation_coord="sky",
                observing_day=_observing_day(begin, offset),
                observing_day_offset=offset,
                observation_counter=exposure_id,
                has_simulated_content=False,
                can_see_sky=True,
            )

    # There may be a similar generate_calibrations method for generating
    # off-sky exposure metadata in the future.  That should be able to feed
    # make_exposure_records as well.

    def register(self, butler: Butler | Registry) -> None:
        """Register this instrument in a butler repository.

        Parameters
        ----------
        butler
            Client for the butler repository.

        Notes
        -----
        This inserts ``instrument``, ``physical_filter``, and ``detector``
        dimension records.  `TestCamera` itself is used as the instrument
        class, despite it not being a true `lsst.pipe.base.Instrument`
        subclass.
        """
        registry = butler.registry if isinstance(butler, Butler) else butler
        registry.syncDimensionData(
            "instrument",
            {
                "name": self.name,
                "class_name": get_full_type_name(self),
                "visit_system": _VISIT_SYSTEM_ONE_TO_ONE,
                "visit_max": self.observation_id_limit,
                "exposure_max": self.observation_id_limit,
                "detector_max": len(self.detectors),
            },
        )
        for filter_name, band in self.physical_filters.items():
            registry.syncDimensionData(
                "physical_filter",
                {"instrument": self.name, "name": filter_name, "band": band},
            )
        for detector in self.detectors.values():
            registry.syncDimensionData(
                "detector",
                {
                    "instrument": self.name,
                    "id": detector.id,
                    "raft": detector.name[0],
                    "name_in_raft": detector.name[1:],
                    "full_name": detector.name,
                    "purpose": detector.type.value,
                },
            )

    def make_sky_projections(self, obs_info: ObservationInfo) -> dict[int, SkyProjection]:
        """Make per-detector sky projections for an observation.

        Parameters
        ----------
        obs_info
            Observation metadata that includes `~ObservationInfo.tracking_ra`,
            `~ObservationInfo.tracking_dec`, and `~ObservationInfo.sky_angle`.

        Returns
        -------
        `dict` [ `int`, `..SkyProjection` ]
            Mapping of sky projections, keyed by detector ID.
        """
        if obs_info.tracking_radec is None:
            raise ValueError("ObservationInfo has no tracking_radec.")
        if obs_info.boresight_rotation_angle is None:
            raise ValueError("ObservationInfo has no boresight_rotation_angle.")
        return {
            detector_id: SkyProjection(
                self.frames[self.frames.detector(detector_id), self.frames.field_angle()].then(
                    Transform.sky_rotation(
                        self.frames.field_angle(),
                        pointing=obs_info.tracking_radec,
                        rotation=obs_info.boresight_rotation_angle,
                    )
                )
            )
            for detector_id in self.detectors
        }

    def make_exposure_records(self, obs_info: ObservationInfo) -> list[DimensionRecord]:
        """Create butler dimension records from exposure metadata.

        Parameters
        ----------
        obs_info
            Observation metadata generated by `generate_observations`.

        Returns
        -------
        `list` [`lsst.daf.butler.DimensionRecord`]
            List of dimension records containing ``exposure``, ``group``, and
            ``day_obs``.

        Notes
        -----
        This is a simplified reimplementation of the production
        `lsst.obs.base.ingest.RawIngestTask` logic for generating dimension
        records from `astro_metadata_translator.ObservationInfo`, with no
        backwards compatibility and no support for any instruments other than
        this test camera.
        """
        missing = [
            name
            for name in (
                "instrument",
                "exposure_id",
                "observation_id",
                "physical_filter",
                "exposure_group",
                "observation_type",
            )
            if getattr(obs_info, name, None) is None
        ]
        if missing:
            raise ValueError(f"ObservationInfo is missing required fields: {missing}.")
        universe = DimensionUniverse()
        instrument = str(obs_info.instrument)
        begin = obs_info.datetime_begin
        end = obs_info.datetime_end
        exposure_time_requested = obs_info.exposure_time_requested
        if begin is None or end is None or exposure_time_requested is None:
            raise ValueError(
                "ObservationInfo must have datetime_begin, datetime_end and exposure_time_requested set."
            )
        if end < begin:
            end = begin
        offset = (
            _as_timedelta(obs_info.observing_day_offset)
            if obs_info.observing_day_offset is not None
            else _as_timedelta(self.observing_day_offset)
        )
        day_obs = (
            obs_info.observing_day if obs_info.observing_day is not None else _observing_day(begin, offset)
        )
        records: list[DimensionRecord] = [
            universe["group"].RecordClass(instrument=instrument, name=obs_info.exposure_group),
            universe["day_obs"].RecordClass(
                instrument=instrument,
                id=day_obs,
                timespan=Timespan.from_day_obs(day_obs, round(offset.to_value("s"))),
            ),
        ]
        tracking_ra = None
        tracking_dec = None
        if obs_info.tracking_radec is not None:
            icrs = obs_info.tracking_radec.icrs
            tracking_ra = float(icrs.ra.degree)
            tracking_dec = float(icrs.dec.degree)
        sky_angle = None
        if (
            obs_info.boresight_rotation_angle is not None
            and obs_info.boresight_rotation_coord is not None
            and obs_info.boresight_rotation_coord.lower() == "sky"
        ):
            sky_angle = float(obs_info.boresight_rotation_angle.degree)
        zenith_angle = None
        azimuth = None
        if obs_info.altaz_begin is not None:
            zenith_angle = float(obs_info.altaz_begin.zen.degree)
            azimuth = float(obs_info.altaz_begin.az.degree)
        supported = {meta.name for meta in universe["exposure"].metadata}
        extras: dict[str, object] = {}
        for meta_key, info_key in (
            ("has_simulated", "has_simulated_content"),
            ("seq_start", "group_counter_start"),
            ("seq_end", "group_counter_end"),
            ("can_see_sky", "can_see_sky"),
        ):
            if meta_key in supported:
                extras[meta_key] = getattr(obs_info, info_key)
        if "azimuth" in supported:
            extras["azimuth"] = azimuth
        records.append(
            universe["exposure"].RecordClass(
                instrument=instrument,
                id=obs_info.exposure_id,
                obs_id=obs_info.observation_id,
                datetime_begin=begin,
                datetime_end=end,
                exposure_time=float(exposure_time_requested.to_value("s")),
                dark_time=(
                    float(obs_info.dark_time.to_value("s")) if obs_info.dark_time is not None else None
                ),
                observation_type=obs_info.observation_type,
                observation_reason=obs_info.observation_reason,
                day_obs=day_obs,
                seq_num=obs_info.observation_counter,
                physical_filter=obs_info.physical_filter,
                science_program=obs_info.science_program,
                target_name=obs_info.object,
                tracking_ra=tracking_ra,
                tracking_dec=tracking_dec,
                sky_angle=sky_angle,
                zenith_angle=zenith_angle,
                group=obs_info.exposure_group,
                **extras,
            )
        )
        return records

    def make_visit_records(
        self, obs_info: ObservationInfo, sky_projections: Mapping[int, SkyProjection]
    ) -> list[DimensionRecord]:
        """Create butler dimension records from on-sky observation metadata.

        Parameters
        ----------
        obs_info
            Observation metadata generated by `generate_observations`.
        sky_projections
            Projections for each detector, returned by `make_sky_projections`
            from the same ``obs_info``.

        Returns
        -------
        `list` [`lsst.daf.butler.DimensionRecord`]
            List of dimension records, containing ``visit``, ``visit_system``,
            ``visit_definition``, ``visit_system_membership``, and
            ``visit_detector_region``.

        Notes
        -----
        This is a simplified reimplementation of the production
        `lsst.obs.base.define_visits.DefineVisitsTask` logic for generating
        dimension records from metadata and camera geometry, with no backwards
        compatibility and no support for any instruments other than this test
        camera.
        """
        if obs_info.instrument is None or obs_info.exposure_id is None:
            raise ValueError("ObservationInfo must have instrument and exposure_id set.")
        visit_id = obs_info.visit_id if obs_info.visit_id is not None else obs_info.exposure_id
        universe = DimensionUniverse()
        instrument = str(obs_info.instrument)
        begin = obs_info.datetime_begin
        end = obs_info.datetime_end
        if begin is None or end is None:
            raise ValueError("ObservationInfo must have datetime_begin and datetime_end set.")
        if end < begin:
            end = begin
        offset = (
            _as_timedelta(obs_info.observing_day_offset)
            if obs_info.observing_day_offset is not None
            else _as_timedelta(self.observing_day_offset)
        )
        day_obs = (
            obs_info.observing_day if obs_info.observing_day is not None else _observing_day(begin, offset)
        )
        detector_corners: dict[int, list[lsst.sphgeom.UnitVector3d]] = {}
        all_vectors: list[lsst.sphgeom.UnitVector3d] = []
        for detector_id, projection in sky_projections.items():
            bounds = projection.pixel_bounds
            bbox = bounds.bbox if bounds is not None else self.detectors[detector_id].bbox
            corners = XY(
                x=np.array([bbox.min.x, bbox.max.x, bbox.min.x, bbox.max.x]),
                y=np.array([bbox.min.y, bbox.min.y, bbox.max.y, bbox.max.y]),
            )
            sky = projection.pixel_to_sky(corners).icrs
            vectors = [
                lsst.sphgeom.UnitVector3d(np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec))
                for ra, dec in zip(sky.ra.radian, sky.dec.radian)
            ]
            detector_corners[detector_id] = vectors
            all_vectors += vectors
        records: list[DimensionRecord] = [
            universe["visit_system"].RecordClass(
                instrument=instrument, id=_VISIT_SYSTEM_ONE_TO_ONE, name="one-to-one"
            ),
            universe["visit"].RecordClass(
                instrument=instrument,
                id=visit_id,
                name=obs_info.observation_id,
                physical_filter=obs_info.physical_filter,
                day_obs=day_obs,
                exposure_time=(
                    float(obs_info.exposure_time_requested.to_value("s"))
                    if obs_info.exposure_time_requested is not None
                    else None
                ),
                target_name=obs_info.object,
                science_program=obs_info.science_program,
                observation_reason=obs_info.observation_reason,
                timespan=Timespan(begin, end),
                region=lsst.sphgeom.ConvexPolygon.convexHull(all_vectors),
            ),
            universe["visit_definition"].RecordClass(
                instrument=instrument, visit=visit_id, exposure=obs_info.exposure_id
            ),
            universe["visit_system_membership"].RecordClass(
                instrument=instrument, visit=visit_id, visit_system=_VISIT_SYSTEM_ONE_TO_ONE
            ),
        ]
        for detector_id, vectors in detector_corners.items():
            records.append(
                universe["visit_detector_region"].RecordClass(
                    instrument=instrument,
                    visit=visit_id,
                    detector=detector_id,
                    region=lsst.sphgeom.ConvexPolygon.convexHull(vectors),
                )
            )
        return records
