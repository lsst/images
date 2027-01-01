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
import string
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import astropy.time
import astropy.units as u
import numpy as np
from astro_metadata_translator import MetadataTranslator, ObservationInfo
from astropy.coordinates import Angle, SkyCoord
from tadpl import (
    YX,
    Box,
    DetectorFrame,
    FieldAngleFrame,
    FocalPlaneFrame,
    SkyProjection,
    Transform,
)
from tadpl.fields import BaseField
from tadpl.psfs import PointSpreadFunction
from tadpl.tests.scene import Defect, Scene, SceneFields, Source

import lsst.sphgeom
from lsst.daf.butler import Butler, DimensionRecord, DimensionUniverse, Registry, Timespan
from lsst.utils.introspection import get_full_type_name

from ..cameras import (
    Amplifier,
    CameraFrameSet,
    Detector,
    DetectorAttributes,
    DetectorType,
    Orientation,
    ReadoutCorner,
)

_VISIT_SYSTEM_ONE_TO_ONE = 0  # duplicates a value in obs_base, which we don't want to depend on here.

#: Physical types and detector pixel shapes used by `TestCamera.build` when
#: no mapping is given.  The two shapes differ by a few pixels so that even
#: the smallest grids exercise heterogeneous detector sizes.
_DEFAULT_DETECTOR_SHAPES: Mapping[str, YX[int]] = {
    "type1": YX(y=120, x=128),
    "type2": YX(y=114, x=124),
}


def _as_timedelta(value: astropy.time.TimeDelta | u.Quantity) -> astropy.time.TimeDelta:
    if isinstance(value, astropy.time.TimeDelta):
        return value
    return astropy.time.TimeDelta(value.to_value(u.s), format="sec", scale="tai")


@dataclasses.dataclass
class TestCamera:
    """A test helper that holds a synthetic camera definition and uses it
    to generate observations.

    Notes
    -----
    Detectors fill an ``n_detector_rows`` by ``n_detector_cols`` grid of
    equally sized cells (rafts are rows), with each row sharing a physical
    type, cycling through the physical types row by row.  The top-right cell
    instead holds two wavefront sensors: one chip's worth of pixels split in
    two along x (the half facing the science grid is ``intra``, the outer
    half ``extra``), forming a single-cell raft of their own.  Detectors whose
    row-plus-column index is 1 modulo 4 are rotated by 90 degrees.  Detector
    IDs run row-major from ``1`` over the science cells, with the two
    wavefront sensors last.  Names are opaque beyond being mutually distinct
    and coming from `TestCamera.detector_name`; the raft grouping they encode
    (grid rows, plus one raft for the wavefront sensors) is what the ``raft``
    and ``name_in_raft`` butler fields carry.  Sizes, gaps, rotations, and
    vendor heterogeneity are all LSSTCam-motivated but deliberately smaller
    and simpler.

    The butler dimension records follow conventions broadly consistent with
    `lsst.daf.butler.tests.registry_data` (because the butler test data was
    generated first, and did not use a camera model); the camera geometry is
    unrelated to that data.

    Amplifiers are minimal placeholders that should not be accessed; a future
    update may change these to make them more realistic without warning.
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

    See `astro_metadata_translator.MetadataTranslator.observing_date_to_observing_day`
    for more information.
    """  # noqa: W505

    observation_id_limit: int = 1024
    """One past the maximum value for exposure and visit IDs."""

    saturation_level: dict[int, u.Quantity] = dataclasses.field(default_factory=dict)
    """Maximum pixel values (saturation levels) keyed by science detector ID.

    Detectors absent from this mapping do not saturate; wavefront sensors
    are always absent (since we never make `tadpl.tests.scene.Scene` objects
    for them).  Quantities may be in instrumental or calibrated units.
    """

    defects: dict[int, list[Defect]] = dataclasses.field(default_factory=dict)
    """Camera-intrinsic defects keyed by science detector ID.

    These are constant across observations.  Wavefront sensors are always
    absent (since we never make `tadpl.tests.scene.Scene` objects for them).
    Defect bounding boxes must lie inside the bounding box of the detector
    they are applied to.
    """

    @staticmethod
    def build(
        *,
        pixel_scale: u.Quantity = 0.2 * u.arcsec,
        name: str = "Cam2",
        has_parity_flip: bool = False,
        bands: Iterable[str] = ("g", "r", "r"),
        pixel_size: u.Quantity = 0.01 * u.mm,
        n_detector_rows: int = 2,
        n_detector_cols: int = 2,
        detector_shapes: Mapping[str, YX[int]] | None = None,
        wfs_physical_type: str | None = "type1",
        detector_gap: u.Quantity = 1.0 * u.mm,
        observing_day_offset: u.Quantity = 12.0 * u.h,
        observation_id_limit: int = 1024,
        detector_rotations: Mapping[int, u.Quantity] | None = None,
        saturation_level: Mapping[int | str, u.Quantity] | None = None,
        defects: Mapping[int | str, Iterable[Defect]] | None = None,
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
            Nominal pixel size (assumed square) in the focal plane, shared by
            all physical types.  Its units set the units of the camera's
            focal-plane coordinates; ``detector_gap`` and all derived
            positions are converted to them.
        n_detector_rows
            Number of detector rows, each one raft.  Must be at least 2.
        n_detector_cols
            Number of detector columns.  Must be at least 2.
        detector_shapes
            Mapping from physical type name to detector shape ``(y, x)`` in
            pixels.  Must contain at least one entry and no more than
            ``n_detector_rows``, since we cycle to a new physical type every
            row (rows are also rafts).  The grid layout assumes detectors
            are approximately square, so detectors that are not may have a lot
            of space between them.  The default is two types, ``type1`` and
            ``type2``, with shapes ``(y=120, x=128)`` and ``(y=114, x=124)``,
            respectively.
        wfs_physical_type
            Physical type (a key of ``detector_shapes``) of the wavefront
            sensors, which occupies the top-right cell as a single-cell raft
            split in two along x. Set to `None` for a camera with no wavefront
            sensors.
        detector_gap
            Minimum gap between adjacent grid cells.  Cells are sized to the
            largest detector extent in either orientation.  The default value
            is roughly realistic in an absolute (number of pixels) sense, but
            large as a fraction of the detector size (which is intentionally
            small).
        observing_day_offset
            Offset applied to the ``day_obs`` roll-over boundary; see
            `TestCamera.observing_day_offset`.
        observation_id_limit
            Upper bound on exposure and visit IDs; see
            `TestCamera.observation_id_limit`.
        detector_rotations
            Mapping from detector ID to its rotation angle in the focal plane
            (`..cameras.Orientation.yaw`).  IDs that are not actually
            generated and wavefront sensor IDS are ignored.
        saturation_level
            Forwarded to `TestCamera.setup_scene_options`.
        defects
            Forwarded to `TestCamera.setup_scene_options`.

        Returns
        -------
        camera : `TestCamera`
            The populated test helper.

        Notes
        -----
        Detector IDs are generated row-major starting from one.  Detector
        names are opaque but given by the `detector_name` function.  Detector
        serials and raft names are guaranteed to be unique but are otherwise
        unspecified.

        Amplifiers are minimal placeholders that should not be accessed; a
        future update may change these to make them more realistic without
        warning.
        """
        if n_detector_rows < 2 or n_detector_cols < 2:
            raise ValueError(
                f"n_detector_rows and n_detector_cols must both be at least 2, got "
                f"{n_detector_rows} and {n_detector_cols}."
            )
        # Science rows get letters A-Y: the wavefront sensor raft reserves
        # the row letter at n_detector_rows.
        max_rows = len(string.ascii_uppercase) - 1
        max_cols = len(string.ascii_lowercase)
        if n_detector_rows > max_rows or n_detector_cols > max_cols:
            raise ValueError(
                f"n_detector_rows must be at most {max_rows} and n_detector_cols at most {max_cols} "
                f"(letters run out), got {n_detector_rows} and {n_detector_cols}."
            )
        if pixel_size.unit.physical_type != "length":
            raise ValueError("pixel_size must have length units.")
        if pixel_size <= 0.0 * pixel_size.unit or detector_gap <= 0.0 * pixel_size.unit:
            raise ValueError("pixel_size and detector_gap must both be positive.")
        detector_shapes = TestCamera._build_detector_shapes(
            n_detector_rows, detector_shapes, wfs_physical_type
        )
        if detector_rotations is None:
            detector_rotations = {}
        # pixel_size's units define the focal plane's units; every other
        # focal-plane quantity is converted to them.
        focal_plane = FocalPlaneFrame(instrument=name, unit=pixel_size.unit)
        field_angle = FieldAngleFrame(instrument=name)
        focal_plane_to_field_angle = Transform.gnomonic(focal_plane, field_angle, pixel_scale / pixel_size)
        if has_parity_flip:
            # Mirror the focal plane x axis in front of the projection.
            focal_plane_to_field_angle = Transform.affine(
                focal_plane, focal_plane, np.diag([-1.0, 1.0, 1.0])
            ).then(focal_plane_to_field_angle)
        attributes = TestCamera._build_detector_attributes(
            n_detector_rows,
            n_detector_cols,
            detector_shapes,
            pixel_size=pixel_size,
            detector_gap=detector_gap,
            wfs_physical_type=wfs_physical_type,
            detector_rotations=detector_rotations,
        )
        detector_transforms = {
            detector_id: detector_attributes.orientation.to_transform(
                DetectorFrame(instrument=name, detector=detector_id, bbox=detector_attributes.bbox),
                focal_plane,
                pixel_size,
            )
            for detector_id, detector_attributes in attributes.items()
        }
        frames = CameraFrameSet.from_transforms(
            focal_plane_to_field_angle=focal_plane_to_field_angle,
            detector_to_focal_plane=detector_transforms.values(),
        )
        detectors = {
            detector_id: Detector(
                detector_attributes,
                [
                    Amplifier(
                        name=f"{detector_attributes.name}-A",
                        bbox=detector_attributes.bbox,
                        readout_corner=ReadoutCorner.LL,
                    )
                ],
                frames,
            )
            for detector_id, detector_attributes in attributes.items()
        }
        physical_filters = TestCamera._build_physical_filters(name, bands)
        camera = TestCamera(
            name=name,
            frames=frames,
            detectors=detectors,
            physical_filters=physical_filters,
            observing_day_offset=observing_day_offset,
            observation_id_limit=observation_id_limit,
        )
        camera.setup_scene_options(saturation_level=saturation_level, defects=defects)
        return camera

    def setup_scene_options(
        self,
        *,
        saturation_level: Mapping[int | str, u.Quantity] | None = None,
        defects: Mapping[int | str, Iterable[Defect]] | None = None,
    ) -> None:
        """Resolve camera-level scene rendering options for this camera.

        Parameters
        ----------
        saturation_level
            Mapping from detector ID or physical type to the saturation level
            in `tadpl.tests.scene.SceneFields.saturation_level`.  Detector ID
            entries take precedence.
        defects
            Mapping from detector ID or physical type to a list of defects
            that are present in every scene for the matching detector(s).
            Multiple matches for a detector are concatenated.

        Notes
        -----
        Provided arguments replace `TestCamera.saturation_level` and
        `TestCamera.defects` outright; omitted arguments leave the
        corresponding attribute untouched (pass an empty mapping to clear
        one).  Because scenes are rendered only for science detectors, the
        values associated with physical type keys apply only to
        `~..camera.DetectorType.SCIENCE` detectors.

        Raises
        ------
        LookupError
            Raised if a key does not correspond to a detector ID or physical
            type.
        ValueError
            Raised if a detector ID key matches a detector with its type not
            equal to `~..camera.DetectorType.SCIENCE`.
        """
        science = [detector for detector in self.detectors.values() if detector.type is DetectorType.SCIENCE]
        if saturation_level is not None:
            self._check_scene_option_keys(saturation_level, "saturation_level")
            # TODO: consider a dict.pop(..., None) chain on a dict copy
            # followed by an expectation that it's empty.
            levels_by_id = {k: v for k, v in saturation_level.items() if isinstance(k, int)}
            levels_by_type = {k: v for k, v in saturation_level.items() if isinstance(k, str)}
            saturation_levels: dict[int, u.Quantity] = {}
            for detector in science:
                level = levels_by_id.get(detector.id, levels_by_type.get(detector.physical_type))
                if level is not None:
                    saturation_levels[detector.id] = level
            self.saturation_level = saturation_levels
        if defects is not None:
            self._check_scene_option_keys(defects, "defects")
            defects_by_id = {k: v for k, v in defects.items() if isinstance(k, int)}
            defects_by_type = {k: v for k, v in defects.items() if isinstance(k, str)}
            defect_lists: dict[int, list[Defect]] = {}
            for detector in science:
                detector_defects = [
                    *defects_by_type.get(detector.physical_type, ()),
                    *defects_by_id.get(detector.id, ()),
                ]
                if detector_defects:
                    defect_lists[detector.id] = detector_defects
            self.defects = defect_lists

    def _check_scene_option_keys(
        self,
        options: Mapping[Any, object],
        name: str,
        *,
        allow_physical_types: bool = True,
    ) -> None:
        """Check the keys of a scene option mapping.

        Parameters
        ----------
        options
            Mapping whose keys are checked.
        name
            Name of the mapping, for error messages.
        allow_physical_types
            Whether physical type name keys are accepted in addition to
            detector ID keys.

        Raises
        ------
        LookupError
            Raised if a key is neither a detector ID nor a physical type, or
            if ``allow_physical_types`` is false and a key is a physical type.
        ValueError
            Raised if a detector ID key names a non-science detector.
        """
        physical_types = {detector.physical_type for detector in self.detectors.values()}
        for key in options:
            if isinstance(key, int):
                detector = self.detectors.get(key)
                if detector is None:
                    raise LookupError(f"{name} key {key} is not a detector ID or physical type.")
                if detector.type is not DetectorType.SCIENCE:
                    raise ValueError(f"{name} key {key} names a {detector.type.value} detector.")
            elif not allow_physical_types:
                raise LookupError(f"{name} key {key!r} must be a detector ID.")
            elif key not in physical_types:
                raise LookupError(f"{name} key {key!r} is not a detector ID or physical type.")

    @staticmethod
    def detector_name(row: int, col: int, label: str | None = None) -> str:
        """Name of the detector occupying a cell of the grid built by
        `TestCamera.build`.

        Parameters
        ----------
        row
            Grid row index.  Science rows run ``0`` to
            ``n_detector_rows - 1``; the wavefront sensor raft occupies row
            ``n_detector_rows``.
        col
            Grid column index.
        label
            Modifier for the two halves of the split wavefront sensor
            chip: ``"intra"`` for the half facing the science grid,
            ``"extra"`` for the outward-facing half, `None` for science
            detectors.
        """
        name = f"{string.ascii_uppercase[row]}{string.ascii_lowercase[col]}"
        return name if label is None else f"{name}_{label}"

    @staticmethod
    def _build_detector_shapes(
        n_detector_rows: int,
        detector_shapes: Mapping[str, YX[int]] | None,
        wfs_physical_type: str | None,
    ) -> Mapping[str, YX[int]]:
        """Normalize and validate the ``detector_shapes`` mapping of
        `TestCamera.build`.

        Parameters
        ----------
        n_detector_rows
            Number of detector rows the grid will have.
        detector_shapes
            Mapping from physical type name to detector shape, or `None`
            for `TestCamera.build`'s default.
        wfs_physical_type
            Physical type of the wavefront sensor chip, or `None` if the
            camera has none.

        Returns
        -------
        detector_shapes : `~collections.abc.Mapping`
            The given or default mapping of physical type names to
            shapes, once validated.

        Raises
        ------
        ValueError
            If the mapping is empty, has an invalid shape, has more
            physical types than rows (so one would never appear), or names
            a wavefront sensor type that is absent from the mapping or
            cannot be split in two along x.
        """
        if detector_shapes is None:
            detector_shapes = _DEFAULT_DETECTOR_SHAPES
        if not detector_shapes or any(shape.x < 1 or shape.y < 1 for shape in detector_shapes.values()):
            raise ValueError("detector_shapes must map at least one physical type to positive shapes.")
        if len(detector_shapes) > n_detector_rows:
            raise ValueError(
                f"detector_shapes maps {len(detector_shapes)} physical types, more than the "
                f"{n_detector_rows} detector rows, so at least one would never appear."
            )
        if wfs_physical_type is not None:
            if wfs_physical_type not in detector_shapes:
                raise ValueError(
                    f"wfs_physical_type={wfs_physical_type!r} is not one of the detector_shapes "
                    f"keys {sorted(detector_shapes)}."
                )
            if detector_shapes[wfs_physical_type].x < 2:
                raise ValueError("The wavefront sensor chip must have at least two pixel columns to split.")
        return detector_shapes

    @staticmethod
    def _build_detector_attributes(
        n_detector_rows: int,
        n_detector_cols: int,
        detector_shapes: Mapping[str, YX[int]],
        pixel_size: u.Quantity,
        detector_gap: u.Quantity,
        wfs_physical_type: str | None,
        detector_rotations: Mapping[int, u.Quantity],
    ) -> dict[int, DetectorAttributes]:
        """Lay out the detector grid of `TestCamera.build`.

        Parameters
        ----------
        n_detector_rows
            Number of detector rows, each one raft.
        n_detector_cols
            Number of detector columns.
        detector_shapes
            Validated mapping from physical type name to detector shape;
            row ``r`` uses the ``r``-th key, cycling.
        pixel_size
            Nominal (square) pixel size; its units set the units of the
            stored focal-plane coordinates.
        detector_gap
            Minimum gap between adjacent grid cells.
        wfs_physical_type
            Physical type of the wavefront sensor chip, or `None` if the
            camera has none.
        detector_rotations
            Mapping from detector ID to its rotation angle in the focal plane
            (`..cameras.Orientation.yaw`).  IDs that are not actually
            generated and wavefront sensor IDS are ignored.

        Returns
        -------
        attributes : `dict` [ `int`, `DetectorAttributes` ]
            The detectors' attributes, keyed by detector ID.  IDs run
            row-major from 1 over the science cells, with the two wavefront
            sensors taking the last IDs.
        """
        # We define the grid by the largest detector size in any dimension,
        # as an easy way to keep the grid regular and reasonably-spaced (at
        # least for nearly-square detectors).
        step = max(max(shape.x, shape.y) for shape in detector_shapes.values()) * pixel_size + detector_gap
        attributes: dict[int, DetectorAttributes] = {}
        detector_id = 0
        type_keys = list(detector_shapes)
        wfs_cell = (n_detector_rows - 1, n_detector_cols - 1)
        for row in range(n_detector_rows):
            physical_type = type_keys[row % len(type_keys)]
            nominal = detector_shapes[physical_type]
            for col in range(n_detector_cols):
                if wfs_physical_type is not None and (row, col) == wfs_cell:
                    continue
                detector_id += 1
                bbox = Box.from_shape(nominal)
                attributes[detector_id] = DetectorAttributes(
                    name=TestCamera.detector_name(row, col),
                    id=detector_id,
                    type=DetectorType.SCIENCE,
                    serial=str(detector_id),
                    bbox=bbox,
                    orientation=Orientation.centered_at(
                        x=(col - (n_detector_cols - 1) / 2.0) * step,
                        y=(row - (n_detector_rows - 1) / 2.0) * step,
                        bbox=bbox,
                        yaw=detector_rotations.get(detector_id, 0.0 * u.radian),
                        focal_plane_unit=pixel_size.unit,
                    ),
                    pixel_size=pixel_size.value,
                    physical_type=physical_type,
                )
        if wfs_physical_type is not None:
            # One chip in its own single-cell raft at the grid's top-right
            # corner, split down the middle along x (the two halves touch, as
            # on a real wavefront sensor).  The half facing the science grid
            # is the intra-raft one; the outer half is extra-raft.
            wfs_shape = detector_shapes[wfs_physical_type]
            cell_x = ((n_detector_cols - 1) / 2.0) * step
            cell_y = ((n_detector_rows - 1) / 2.0) * step
            edge_x = cell_x - (wfs_shape.x * pixel_size) / 2.0
            half_widths = ((wfs_shape.x + 1) // 2, wfs_shape.x // 2)
            for label, width in zip(("intra", "extra"), half_widths, strict=True):
                center_x = edge_x + (width * pixel_size) / 2.0
                edge_x = edge_x + width * pixel_size
                detector_id += 1
                bbox = Box.from_shape(YX(y=wfs_shape.y, x=width))
                attributes[detector_id] = DetectorAttributes(
                    name=TestCamera.detector_name(n_detector_rows, n_detector_cols - 1, label),
                    id=detector_id,
                    type=DetectorType.WAVEFRONT,
                    serial=str(detector_id),
                    bbox=bbox,
                    orientation=Orientation.centered_at(
                        x=center_x, y=cell_y, bbox=bbox, focal_plane_unit=pixel_size.unit
                    ),
                    pixel_size=pixel_size.value,
                    physical_type=wfs_physical_type,
                )
        return attributes

    @staticmethod
    def _build_physical_filters(name: str, bands: Iterable[str]) -> dict[str, str]:
        """Map physical filter names to band names, as `TestCamera.build`
        does.

        Parameters
        ----------
        name
            Instrument name.
        bands
            Band names; a band may appear more than once.

        Returns
        -------
        physical_filters : `dict` [ `str`, `str` ]
            Mapping of physical filter names of the form
            ``"{name}-{BAND}{n}"`` to band names, where ``n`` is a counter
            (starting at ``1``) used only for bands that appear more than
            once.
        """
        band_list = list(bands)
        band_counts = collections.Counter(band_list)
        band_seen: collections.Counter[str] = collections.Counter()
        physical_filters: dict[str, str] = {}
        for band in band_list:
            band_seen[band] += 1
            counter = str(band_seen[band]) if band_counts[band] > 1 else ""
            physical_filters[f"{name}-{band.upper()}{counter}"] = band
        return physical_filters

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
        not included so the spacing does not change.  ``dark_time`` is always
        zero.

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

        if jitter != 0.0 * u.s and rng is None:
            raise TypeError("'rng' must be provided if 'jitter' is not zero.")

        if dither != 0.0 * u.deg and rng is None:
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
            if jitter != 0.0 * u.s:
                assert rng is not None, "Guaranteed at the top of this function."
                actual += rng.normal() * jitter
            if dither != 0.0 * u.deg:
                assert rng is not None, "Guaranteed at the top of this function."
                nominal = nominal.directional_offset_by(
                    position_angle=Angle(rng.uniform(0.0, 2.0 * np.pi), "rad"),
                    separation=dither * np.sqrt(rng.uniform()),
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
                observing_day=MetadataTranslator.observing_date_to_observing_day(begin, offset),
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
            obs_info.observing_day
            if obs_info.observing_day is not None
            else MetadataTranslator.observing_date_to_observing_day(begin, offset)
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
        self, obs_info: ObservationInfo, sky_projections: Mapping[int, SkyProjection] | None = None
    ) -> list[DimensionRecord]:
        """Create butler dimension records from on-sky observation metadata.

        Parameters
        ----------
        obs_info
            Observation metadata generated by `generate_observations`.
        sky_projections
            Projections for each detector, returned by `make_sky_projections`
            from the same ``obs_info``.  If not provided,
            `make_sky_projections` will be called internally.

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
        if sky_projections is None:
            sky_projections = self.make_sky_projections(obs_info)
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
            obs_info.observing_day
            if obs_info.observing_day is not None
            else MetadataTranslator.observing_date_to_observing_day(begin, offset)
        )
        detector_corners: dict[int, list[lsst.sphgeom.UnitVector3d]] = {}
        all_vectors: list[lsst.sphgeom.UnitVector3d] = []
        for detector_id, projection in sky_projections.items():
            bounds = projection.pixel_bounds
            bbox = bounds.bbox if bounds is not None else self.detectors[detector_id].bbox
            footprint = bbox.to_polygon()
            sky = projection.pixel_to_sky(YX(x=footprint.x_vertices, y=footprint.y_vertices)).icrs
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

    @staticmethod
    def insert_dimension_records(butler: Butler, records: Iterable[DimensionRecord]) -> None:
        """Insert dimension records of the types generated by
        `make_exposure_records` and `make_visit_records` in the correct order.

        Parameters
        ----------
        butler
            Client for the butler repository.
        records
            Dimension records to insert.

        Notes
        -----
        `register` must be called at least once before these dimension records
        can be inserted.

        Existing dimension records with the same keys are skipped, to allow
        this method to be called multiple times with overlapping records (e.g.
        observations with the same observing day).
        """
        by_element: dict[str, list[DimensionRecord]] = {}
        dimensions = butler.dimensions.empty
        for record in records:
            by_element.setdefault(record.definition.name, []).append(record)
            dimensions = dimensions.union(record.definition.minimal_group)
        for element in dimensions.elements:
            if records_for_element := by_element.get(element, []):
                butler.registry.insertDimensionData(element, *records_for_element, skip_existing=True)

    def make_observation_scenes(
        self,
        obs_info: ObservationInfo,
        *,
        unit: u.UnitBase = u.nJy,
        psfs: Mapping[int, PointSpreadFunction] | None = None,
        photometric_scalings: Mapping[int, BaseField] | None = None,
        psf_fwhm: u.Quantity = 4.0 * u.pix,
        photometric_factor: u.Quantity = 2.0 * u.nJy / u.electron,
        bg_noise_variance: u.Quantity | None = None,
        source_noise_gain: u.Quantity = 1.0 * u.electron,
        sources: Iterable[Source] = (),
        defects: Mapping[int, Iterable[Defect]] | None = None,
        mask_planes: Mapping[str, str] | None = None,
    ) -> dict[int, Scene]:
        """Construct `~tadpl.tests.scene.Scene` objects for rendering images
        of the given observation (one for each science detector).

        Parameters
        ----------
        obs_info
            Observational metadata.
        unit
            Units for image pixels.
        psfs
            Mapping from science detector ID to the point-spread function for
            that detector.  Detectors absent from the mapping get a Gaussian
            PSF of ``psf_fwhm``.
        photometric_scalings
            Mapping from science detector ID to the field that maps
            instrumental units to calibrated units.  Detectors absent from
            the mapping get a constant scaling of ``photometric_factor``.
        psf_fwhm
            Full width at half-maximum for a Gaussian PSF, used for detectors
            with no entry in ``psfs``.
        photometric_factor
            Unit-aware scalar that maps instrumental units to calibrated
            units, used for detectors with no entry in
            ``photometric_scalings``.
        bg_noise_variance
            Background noise added to every pixel (variance), in ``unit``
            squared.  `None` selects zero.
        source_noise_gain
            Noise from sources (variance), as a multiplier on the flux.  May
            be dimensionless or relate instrumental to calibrated units or
            vice versa.
        sources
            Sources to add.  This should generally only include sources
            specific to a subset of observations; sources added to all
            observations should be passed to `~tadpl.tests.scene.Scene`
            render methods.
        defects
            Mapping from science detector ID to single-observation defects to
            add to that detector's scenes, in addition to the static
            `TestCamera.defects`.
        mask_planes
            Planes for the attached masks, as a mapping from name to
            description.

        Returns
        -------
        scenes
            Mapping of scenes, keyed by science detector ID.

        Raises
        ------
        LookupError
            Raised if a key of ``psfs``, ``photometric_scalings``, or
            ``defects`` is not a science detector ID.
        ValueError
            Raised if a detector ID key names a non-science detector.
        """
        sky_projections = self.make_sky_projections(obs_info)
        sources = list(sources)
        if psfs is not None:
            self._check_scene_option_keys(psfs, "psfs", allow_physical_types=False)
        if photometric_scalings is not None:
            self._check_scene_option_keys(
                photometric_scalings,
                "photometric_scalings",
                allow_physical_types=False,
            )
        if defects is not None:
            self._check_scene_option_keys(defects, "defects", allow_physical_types=False)
        scenes = {}
        for detector in self.detectors.values():
            if detector.type is not DetectorType.SCIENCE:
                continue
            fields = SceneFields(
                bbox=detector.bbox,
                unit=unit,
                bg_noise_variance=bg_noise_variance,
                source_noise_gain=source_noise_gain,
                saturation_level=self.saturation_level.get(detector.id),
                defects=[
                    *self.defects.get(detector.id, ()),
                    *(defects or {}).get(detector.id, ()),
                ],
                mask_planes=dict(mask_planes or {}),
            )
            scenes[detector.id] = Scene(
                fields,
                sky_projections[detector.id],
                psf=(psfs or {}).get(detector.id),
                psf_fwhm=psf_fwhm.to_value(u.pix),
                photometric_scaling=(photometric_scalings or {}).get(detector.id),
                photometric_factor=photometric_factor,
                sources=sources,
            )
        return scenes
