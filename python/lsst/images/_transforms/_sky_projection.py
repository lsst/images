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

__all__ = ("SkyProjection", "SkyProjectionAstropyView", "SkyProjectionSerializationModel")

import functools
import itertools
import statistics
from collections.abc import Collection
from typing import TYPE_CHECKING, Any, ClassVar, Self, TypeVar, assert_type, cast, final, overload

import astropy.units as u
import astropy.wcs
import numpy as np
import numpy.typing as npt
import pydantic
from astropy.coordinates import ICRS, Latitude, Longitude, SkyCoord
from astropy.wcs.wcsapi import BaseLowLevelWCS, HighLevelWCSMixin

from .._geom import XY, YX, Bounds, Box
from ..describe import DescribableMixin, DescribeOptions, FieldRole, Report, ReportField, ReportTable
from ..serialization import ArchiveTree, InputArchive, InvalidParameterError, OutputArchive
from ..utils import is_none
from . import _ast as astshim
from ._frames import Frame, GeneralFrame, SkyFrame
from ._transform import Transform, TransformSerializationModel, _ast_apply

if TYPE_CHECKING:
    try:
        from lsst.afw.geom import SkyWcs as LegacySkyWcs
    except ImportError:
        type LegacySkyWcs = Any  # type: ignore[no-redef]


# This pre-python-3.12 declaration is needed by Sphinx (probably the
# autodoc-typehints plugin.
F = TypeVar("F", bound=Frame)
P = TypeVar("P", bound=pydantic.BaseModel)


def _ast_skyframe_axis_labels(frame: astshim.SkyFrame) -> tuple[str, str]:
    """Return the ``(longitude, latitude)`` axis labels of an AST SkyFrame.

    The AST ``LonAxis``/``LatAxis`` attributes say which frame axis carries
    longitude and which carries latitude, so the labels come back ordered
    longitude-first regardless of the underlying axis order.  For an ICRS
    frame these are ``("Right ascension", "Declination")``; for a Galactic
    frame ``("Galactic longitude", "Galactic latitude")``.
    """
    return frame.getLabel(frame.lonAxis), frame.getLabel(frame.latAxis)


def _sky_parts(sky: SkyCoord) -> tuple[str, float, str, float]:
    """Return sexagesimal and decimal-degree pieces of a scalar sky position.

    Returns ``(ra_sexagesimal, ra_deg, dec_sexagesimal, dec_deg)``.  Right
    ascension is rendered in sexagesimal hours (``hms``) to a tenth of a
    second and declination in sexagesimal degrees (``dms``) to the nearest
    arcsecond, so the units are unambiguous.
    """
    return (
        sky.ra.to_string(unit=u.hour, sep="hms", pad=True, precision=1),
        sky.ra.deg,
        sky.dec.to_string(sep="dms", pad=True, alwayssign=True, precision=0),
        sky.dec.deg,
    )


def _format_pixel_sky(sky: SkyCoord) -> str:
    """Return the sexagesimal plus labeled decimal-degree form of a sky
    position, e.g. ``"00h00m29.3s +02d07m51s  (RA 0.122076°, Dec 2.130862°)"``.
    """
    ra_sex, ra_deg, dec_sex, dec_deg = _sky_parts(sky)
    return f"{ra_sex} {dec_sex}  (RA {ra_deg:.6f}°, Dec {dec_deg:+.6f}°)"


def _angular_unit(size: u.Quantity) -> u.UnitBase:
    """Return the unit that states an angular size at a readable scale.

    Parameters
    ----------
    size
        Angular size to choose a unit for.
    """
    if size < 1.0 * u.arcmin:
        return u.arcsec
    if size < 1.0 * u.deg:
        return u.arcmin
    return u.deg


def _format_extent(width: u.Quantity, height: u.Quantity, position_angle: u.Quantity) -> str:
    """Return the angular size and orientation of a box on the sky.

    Parameters
    ----------
    width, height
        Great-circle extent along the pixel x and y axes.
    position_angle
        Orientation of the pixel y axis, measured from North toward East.

    Returns
    -------
    extent : `str`
        For example ``"55 x 54 arcsec @ 40 deg E of N"``.

    Notes
    -----
    Each extent gets the unit that suits it, named once when the two agree.
    A long, thin box has no unit that reads well for both of its sides.
    """
    width_unit = _angular_unit(width)
    height_unit = _angular_unit(height)
    if width_unit == height_unit:
        size = f"{width.to_value(width_unit):.3g} x {height.to_value(height_unit):.3g} {width_unit!s}"
    else:
        size = (
            f"{width.to_value(width_unit):.3g} {width_unit!s}"
            f" x {height.to_value(height_unit):.3g} {height_unit!s}"
        )
    # Whole degrees are as fine as an orientation needs to be read to, and
    # rounding takes an angle just short of a full turn back to zero.
    angle = round(position_angle.to_value(u.deg)) % 360
    return f"{size} @ {angle} deg E of N"


@final
class SkyProjection[F: Frame](DescribableMixin):
    """A transform from pixel coordinates to sky coordinates.

    Parameters
    ----------
    pixel_to_sky
        A low-level transform that maps pixel coordinates to sky coordinates.
    fits_approximation
        An approximation to ``pixel_to_sky`` that is guaranteed to have a
        `~Transform.as_fits_wcs` method that does not return `None`.  This
        should not be provided if ``pixel_to_sky`` is itself representable
        as a FITS WCS.

    Notes
    -----
    `Transform` is conceptually immutable (the internal AST Mapping should
    never be modified in-place after construction), and hence does not need to
    be copied when any object that holds it is copied.
    """

    def __init__(
        self, pixel_to_sky: Transform[F, SkyFrame], fits_approximation: Transform[F, SkyFrame] | None = None
    ) -> None:
        self._pixel_to_sky = pixel_to_sky
        if pixel_to_sky.in_frame.unit != u.pix:
            raise ValueError("Transform is not a mapping from pixel coordinates.")
        if pixel_to_sky.out_frame != SkyFrame.ICRS:
            raise ValueError("Transform is not a mapping to ICRS.")
        self._fits_approximation = fits_approximation

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if not isinstance(other, SkyProjection):
            return NotImplemented
        # Even though two approximations could be different and yet consistent
        # with the primary mapping (for example using different tolerances
        # on construction) we require them to be equal to declare that the
        # two objects are equal.
        if self._fits_approximation != other._fits_approximation:
            return False
        return self._pixel_to_sky == other._pixel_to_sky

    @staticmethod
    def from_fits_wcs(
        fits_wcs: astropy.wcs.WCS,
        pixel_frame: F,
        pixel_bounds: Bounds | None = None,
        x0: int = 0,
        y0: int = 0,
    ) -> SkyProjection[F]:
        """Construct a transform from a FITS WCS.

        Parameters
        ----------
        fits_wcs
            FITS WCS to convert.
        pixel_frame
            Coordinate frame for the pixel grid.
        pixel_bounds
            The region that bounds valid pixels for this transform.
        x0
            Logical coordinate of the first column in the array this WCS
            relates to world coordinates.
        y0
            Logical coordinate of the first column in the array this WCS
            relates to world coordinates.

        Notes
        -----
        The ``x0`` and ``y0`` parameters reflect the fact that for FITS, the
        first row and column are always labeled ``(1, 1)``, while in Astropy
        and most other Python libraries, they are ``(0, 0)``.  The `types` in
        this package (e.g. `Image`, `Mask`) allow them to be any pair of
        integers.

        See Also
        --------
        Transform.from_fits_wcs
        """
        return SkyProjection(
            Transform.from_fits_wcs(
                fits_wcs, pixel_frame, SkyFrame.ICRS, in_bounds=pixel_bounds, x0=x0, y0=y0
            )
        )

    @staticmethod
    def from_ast_frame_set(
        ast_frame_set: astshim.FrameSet,
        pixel_frame: F,
        pixel_bounds: Bounds | None = None,
    ) -> SkyProjection[F]:
        """Construct a sky projection from an AST FrameSet.

        The current frame of the FrameSet must be an AST SkyFrame.  Its
        coordinate system is forced to ICRS (AST adjusts the mapping
        automatically) so the resulting Projection is always in ICRS
        regardless of the original sky system.

        Parameters
        ----------
        ast_frame_set
            An AST FrameSet whose base frame is pixel coordinates and
            whose current frame is a SkyFrame (in any supported sky
            coordinate system).
        pixel_frame
            Coordinate frame for the pixel grid.
        pixel_bounds
            The region that bounds valid pixels for this transform.

        Raises
        ------
        ValueError
            If the current frame of the FrameSet is not a SkyFrame.
        """
        current_frame = ast_frame_set.getFrame(ast_frame_set.current, copy=False)
        if not isinstance(current_frame, astshim.SkyFrame):
            raise ValueError(
                "The current frame of the AST FrameSet is not a SkyFrame "
                f"(got {type(current_frame).__name__})."
            )
        current_frame.system = "ICRS"
        return SkyProjection(Transform(pixel_frame, SkyFrame.ICRS, ast_frame_set, in_bounds=pixel_bounds))

    @staticmethod
    def gnomonic(
        point: SkyCoord,
        scale: u.Quantity,
        pixel_frame: F,
        rotation: u.Quantity = 0.0 * u.deg,
    ) -> SkyProjection[F]:
        """Make a gnomonic (i.e. FITS TAN) projection aligned to RA/dec.

        Parameters
        ----------
        point
            Projection reference point, in any astropy sky frame, mapped to
            pixel ``(0, 0)``.
        scale
            Pixel scale in angular units.
        pixel_frame
            Coordinate frame for the pixel grid.
        rotation
            Position angle of the pixel ``y`` axis, measured from North
            toward East.
        """
        tangent_frame = GeneralFrame(unit=u.rad)
        tangent_projection = Transform.gnomonic(pixel_frame, tangent_frame, scale)
        sky_rotation = Transform.sky_rotation(tangent_frame, pointing=point, rotation=rotation)
        return SkyProjection(tangent_projection.then(sky_rotation))

    @property
    def pixel_frame(self) -> F:
        """Coordinate frame for the pixel grid."""
        return self._pixel_to_sky.in_frame

    @property
    def sky_frame(self) -> SkyFrame:
        """Coordinate frame for the sky."""
        return self._pixel_to_sky.out_frame

    def _sky_axis_labels(self) -> tuple[str, str]:
        """Return the ``(longitude, latitude)`` sky-axis labels.

        The labels are read from the AST SkyFrame when the underlying mapping
        exposes one, so a non-ICRS frame (e.g. Galactic) reports its own
        labels.  A projection is always ICRS in practice, so this falls back
        to ``("Right ascension", "Declination")`` when the mapping is not a
        frame set.
        """
        ast_mapping = self._pixel_to_sky._ast_mapping
        if isinstance(ast_mapping, astshim.FrameSet):
            frame = ast_mapping.getFrame(ast_mapping.current, copy=False)
            if isinstance(frame, astshim.SkyFrame):
                return _ast_skyframe_axis_labels(frame)
        return "Right ascension", "Declination"

    @property
    def pixel_bounds(self) -> Bounds | None:
        """The region that bounds valid pixel points (`Bounds` | `None`)."""
        return self._pixel_to_sky.in_bounds

    @property
    def pixel_to_sky_transform(self) -> Transform[F, SkyFrame]:
        """Low-level transform from pixel to sky coordinates (`Transform`)."""
        return self._pixel_to_sky

    @property
    def sky_to_pixel_transform(self) -> Transform[SkyFrame, F]:
        """Low-level transform from sky to pixel coordinates (`Transform`)."""
        return self._pixel_to_sky.inverted()

    @property
    def fits_approximation(self) -> SkyProjection[F] | None:
        """An approximation to this projection that is guaranteed to have an
        `as_fits_wcs` method that does not return `None`.
        """
        return SkyProjection(self._fits_approximation) if self._fits_approximation is not None else None

    def show(self, simplified: bool = False, comments: bool = False) -> str:
        """Return the AST native representation of the transform.

        Parameters
        ----------
        simplified
            Whether to ask AST to simplify the mapping before showing it.
            This will make it much more likely that two equivalent transforms
            have the same `show` result.
        comments
            Whether to include descriptive comments.
        """
        return self._pixel_to_sky.show(simplified=simplified, comments=comments)

    @overload
    def pixel_to_sky(self, point: XY[int | float] | YX[int | float], /) -> SkyCoord: ...

    @overload
    def pixel_to_sky(self, point: XY[npt.ArrayLike] | YX[npt.ArrayLike], /) -> SkyCoord: ...

    @overload
    def pixel_to_sky(
        self, /, *, x: int | float | npt.ArrayLike, y: int | float | npt.ArrayLike
    ) -> SkyCoord: ...

    def pixel_to_sky(
        self,
        point: XY[Any] | YX[Any] | None = None,
        /,
        *,
        x: Any = None,
        y: Any = None,
    ) -> SkyCoord:
        """Transform one or more pixel points to sky coordinates.

        Parameters
        ----------
        point
            An `XY` or `YX` coordinate pair of pixel positions to transform.
            Mutually exclusive with ``x`` and ``y``.
        x : `float` | array-like
            ``x`` values of the pixel points to transform, as a scalar or
            any array-like.  Results are broadcast against ``y``.
            Mutually exclusive with ``point``.
        y : `float` | array-like
            ``y`` values of the pixel points to transform, as a scalar or
            any array-like.  Results are broadcast against ``x``.
            Mutually exclusive with ``point``.

        Returns
        -------
        astropy.coordinates.SkyCoord
            Transformed sky coordinates, with the broadcast shape of ``x``
            and ``y``.
        """
        match point:
            case None:
                if x is None or y is None:
                    raise TypeError("Pass either a point or both x= and y= to 'pixel_to_sky'.")
            case XY() | YX():
                if x is not None or y is not None:
                    raise TypeError("'pixel_to_sky' point argument is mutually exclusive with x= and y=.")
                x, y = point.x, point.y
            case _:
                raise TypeError(f"Unexpected positional argument type: {type(point)!r}.")
        sky_rad = self._pixel_to_sky.apply_forward(x=x, y=y)
        return SkyCoord(ra=sky_rad.x, dec=sky_rad.y, unit=u.rad)

    def sky_to_pixel(self, sky: SkyCoord) -> XY[Any]:
        """Transform one or more sky coordinates to pixels.

        Parameters
        ----------
        sky
            Sky coordinates to transform.  Any shape is supported; the
            result has the same shape as ``sky``.

        Returns
        -------
        `XY` [`numpy.ndarray` | `float`]
            Transformed pixel coordinates with the same shape as ``sky``.
        """
        if sky.frame.name != "icrs":
            sky = sky.transform_to("icrs")
        ra: Longitude = sky.ra
        dec: Latitude = sky.dec
        # cast works around a mypy false positive specific to generic
        # NamedTuple classes: returning XY[Any] from an overloaded function
        # when called with Any-typed arguments produces "Incompatible return
        # value type (got XY[Any], expected XY[Any])".
        return cast(
            XY[Any],
            self._pixel_to_sky.apply_inverse(
                x=ra.to_value(u.rad),
                y=dec.to_value(u.rad),
            ),
        )

    def as_astropy(self, bbox: Box | None = None) -> SkyProjectionAstropyView:
        """Return an `astropy.wcs` view of this `SkyProjection`.

        Parameters
        ----------
        bbox
            Bounding box of the array the view will describe.  This
            projection object is assumed to work on the same coordinate system
            in which ``bbox`` is defined, while the Astropy view will consider
            the first row and column in that box to be ``(0, 0)``.

        Notes
        -----
        This returns an object that satisfies the
        `astropy.wcs.wcsapi.BaseHighLevelWCS` and
        `astropy.wcs.wcsapi.BaseLowLevelWCS` interfaces while evaluating the
        underlying `SkyProjection` itself.  It is *not* an `astropy.wcs.WCS`
        instance, which is a type that also satisfies those interfaces but
        only supports FITS WCS representations (see `as_fits_wcs`).
        """
        return SkyProjectionAstropyView(self._pixel_to_sky._ast_mapping, bbox)

    def as_fits_wcs(self, bbox: Box, allow_approximation: bool = False) -> astropy.wcs.WCS | None:
        """Return a FITS WCS representation of this projection, if possible.

        Parameters
        ----------
        bbox
            Bounding box of the array the FITS WCS will describe.  This
            transform object is assumed to work on the same coordinate system
            in which ``bbox`` is defined, while the FITS WCS will consider the
            first row and column in that box to be ``(0, 0)`` (in Astropy
            interfaces) or ``(1, 1)`` (in the FITS representation itself).
        allow_approximation
            If `True` and this `SkyProjection` holds a FITS approximation to
            itself, return that approximation.
        """
        if allow_approximation and self._fits_approximation:
            return self._fits_approximation.as_fits_wcs(bbox)
        return self._pixel_to_sky.as_fits_wcs(bbox)

    def _nominal_pixel_scale(self, bbox: Box) -> list[float]:
        """Return the nominal pixel scale in arcsec for each sky axis.

        Parameters
        ----------
        bbox : `Box`
            Pixel bounding box over which the scale is characterized.

        Returns
        -------
        `list` [`float`]
            Nominal pixel scale in arcsec/pixel for the longitude and
            latitude axes, in that order.

        Notes
        -----
        This is a port of the Starlink KAPPA ``KPG1_SCALE``/``KPG1_PXSCL``
        routines.  At each of a 3x3 grid of test points it perturbs the pixel
        position by unit offsets along both axes, finds the neighbour that
        moves farthest along each sky axis, and takes the ratio of the
        great-circle sky distance to the pixel-space distance; the per-axis
        result is the median over the grid.  Great-circle distances make the
        result correct near the poles and under coordinate rotation.  The
        scale attaches to the sky axis, so a 90 degree rotation swaps the two
        returned values.
        """
        offsets = [o for o in itertools.product((0.0, 1.0, -1.0), repeat=2) if o != (0.0, 0.0)]
        step_x = 0.3 * bbox.x.size
        step_y = 0.3 * bbox.y.size
        lon_scales: list[float] = []
        lat_scales: list[float] = []
        for dx, dy in itertools.product((-step_x, 0.0, step_x), (-step_y, 0.0, step_y)):
            cx = bbox.x.center + dx
            cy = bbox.y.center + dy
            center = self.pixel_to_sky(x=cx, y=cy)
            neighbours = self.pixel_to_sky(
                x=np.array([cx + o[0] for o in offsets]),
                y=np.array([cy + o[1] for o in offsets]),
            )
            grid0 = self.sky_to_pixel(center)
            gx0, gy0 = float(grid0.x), float(grid0.y)
            lon0 = center.ra.wrap_at(180 * u.deg)
            lat0 = center.dec
            # Longitude axis: neighbour with the largest change in RA.
            dlon = (neighbours.ra.wrap_at(180 * u.deg) - lon0).wrap_at(180 * u.deg)
            probe = SkyCoord(ra=neighbours.ra[int(np.argmax(np.abs(dlon.rad)))], dec=lat0)
            grid = self.sky_to_pixel(probe)
            dpix = np.hypot(float(grid.x) - gx0, float(grid.y) - gy0)
            lon_scales.append(center.separation(probe).to_value(u.arcsec) / dpix)
            # Latitude axis: neighbour with the largest change in Dec.
            dlat = neighbours.dec - lat0
            probe = SkyCoord(ra=lon0, dec=neighbours.dec[int(np.argmax(np.abs(dlat.rad)))])
            grid = self.sky_to_pixel(probe)
            dpix = np.hypot(float(grid.x) - gx0, float(grid.y) - gy0)
            lat_scales.append(center.separation(probe).to_value(u.arcsec) / dpix)
        return [statistics.median(lon_scales), statistics.median(lat_scales)]

    def _describe(
        self, options: DescribeOptions = DescribeOptions(), /, *, bbox: Box | None = None
    ) -> Report:
        """Return a `Report` describing this sky projection.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Rendering options.  `DescribeOptions.brief` returns only the type,
            title, and summary, skipping the pixel and WCS characterization.
        bbox : `Box`, optional
            Pixel bounding box to characterize the projection over.  Defaults
            to the projection's own `pixel_bounds` when it has them.  Given
            either, the report gains the sky coordinates of the box center and
            of the corners of the area the box covers, and the nominal pixel
            scale is characterized over the box; given neither, it falls back
            to the pixel origin.
        """
        if options.brief:
            return Report(
                type_name="SkyProjection",
                title=f"{self.sky_frame.value} coordinates",
                summary=f"{type(self.pixel_frame).__name__} → {self.sky_frame.value}",
            )
        fields: list[ReportField] = []
        # Characterize over the box the caller supplied, falling back to the
        # region the projection itself declares valid.
        box = bbox
        if box is None and self.pixel_bounds is not None:
            box = self.pixel_bounds.bbox

        corners_table: list[ReportTable] = []
        if box is not None:
            cx, cy = box.x.center, box.y.center
            center_sky = self.pixel_to_sky(x=cx, y=cy)
            fields.append(
                ReportField(
                    label="center pixel",
                    value=f"(x={cx:g}, y={cy:g}) → {_format_pixel_sky(center_sky)}",
                    role=FieldRole.DERIVED,
                )
            )
            # Measure the area the box covers rather than the span between
            # outermost pixel centers, so let the polygon own the half-pixel
            # expansion; its vertex order is not part of its interface, so
            # take the bounds from the vertices themselves.
            corners = box.to_polygon()
            x0, x1 = corners.x_vertices.min(), corners.x_vertices.max()
            y0, y1 = corners.y_vertices.min(), corners.y_vertices.max()
            origin = self.pixel_to_sky(x=x0, y=y0)
            width = origin.separation(self.pixel_to_sky(x=x1, y=y0))
            height = origin.separation(self.pixel_to_sky(x=x0, y=y1))
            # Orientation of the pixel y axis at the box center, which is what
            # "E of N" conventionally describes for an image.
            up_sky = self.pixel_to_sky(x=cx, y=cy + 1.0)
            fields.append(
                ReportField(
                    label="Image extent",
                    value=_format_extent(width, height, center_sky.position_angle(up_sky)),
                    role=FieldRole.DERIVED,
                )
            )
        else:
            # No box is available from either source, so the pixel origin is
            # the only place left to sample.  It carries no special meaning
            # for the projection -- the array this describes may lie far from
            # it -- so name the pixel explicitly rather than implying one.
            origin_sky = self.pixel_to_sky(x=0, y=0)
            fields.append(
                ReportField(
                    label="origin pixel",
                    value=f"(x=0, y=0) → {_format_pixel_sky(origin_sky)}",
                    role=FieldRole.DERIVED,
                )
            )

        # The nominal pixel scale is characterized over the box when there is
        # one, otherwise over a single pixel at the origin.
        lon_label, lat_label = self._sky_axis_labels()
        lon_scale, lat_scale = self._nominal_pixel_scale(box if box is not None else Box.factory[0:1, 0:1])
        # Report a single value when the two axes round to the same 0.01 arcsec
        # figure; otherwise name each sky axis with its own scale.
        if round(lon_scale, 2) == round(lat_scale, 2):
            fields.append(
                ReportField(
                    label="Nominal pixel scale", value=f"{lon_scale:.2f} arcsec", role=FieldRole.DERIVED
                )
            )
        else:
            fields.append(
                ReportField(
                    label="Nominal pixel scales",
                    value=f"{lon_label} {lon_scale:.2f} arcsec; {lat_label} {lat_scale:.2f} arcsec",
                    role=FieldRole.DERIVED,
                )
            )

        if box is not None:
            # Walk the same polygon the extent was measured over, whose
            # vertices are expanded by half a pixel to cover the full area the
            # image occupies on the sky rather than its pixel centers.
            rows = []
            for x, y in zip(corners.x_vertices, corners.y_vertices, strict=True):
                ra_sex, ra_deg, dec_sex, dec_deg = _sky_parts(self.pixel_to_sky(x=x, y=y))
                rows.append([f"{x:g}", f"{y:g}", ra_sex, dec_sex, f"{ra_deg:.6f}", f"{dec_deg:+.6f}"])
            corners_table.append(
                ReportTable(
                    title="Corners",
                    columns=["x", "y", "RA", "Dec", "RA (°)", "Dec (°)"],
                    rows=rows,
                )
            )

        # Representability as a FITS WCS depends on the box; without one the
        # answer cannot be determined.
        if self._fits_approximation is not None:
            fits_wcs = "approximate"
        elif box is None:
            fits_wcs = "unknown"
        else:
            fits_wcs = "available" if self.as_fits_wcs(box) is not None else "none"
        fields.append(ReportField(label="fits_wcs", value=fits_wcs, role=FieldRole.DERIVED))

        return Report(
            type_name="SkyProjection",
            title=f"{self.sky_frame.value} coordinates",
            summary=f"{type(self.pixel_frame).__name__} → {self.sky_frame.value}",
            fields=fields,
            tables=corners_table,
        )

    def describe(
        self,
        *,
        brief: bool = False,
        detail: bool = False,
        exclude: Collection[str] = (),
        bbox: Box | None = None,
    ) -> Report:
        """Return a `~lsst.images.Report` describing this sky projection.

        Parameters
        ----------
        brief : `bool`, optional
            Whether to build only what ``repr`` and ``str`` read.
        detail : `bool`, optional
            Whether to include extras that are too expensive for a default
            report.
        exclude : `~collections.abc.Collection` [`str`], optional
            Names of report elements to omit.
        bbox : `~lsst.images.Box`, optional
            Pixel bounding box to characterize the projection over.

        Returns
        -------
        report : `~lsst.images.Report`
            Report describing this sky projection.
        """
        return self._describe(
            DescribeOptions(brief=brief, detail=detail, exclude=frozenset(exclude)), bbox=bbox
        )

    def serialize[P: pydantic.BaseModel](
        self, archive: OutputArchive[P], *, use_frame_sets: bool = False
    ) -> SkyProjectionSerializationModel[P]:
        """Serialize a projection to an archive.

        Parameters
        ----------
        archive
            Archive to serialize to.
        use_frame_sets
            If `True`, decompose the underlying transform and try to reference
            component mappings that were already serialized into a `FrameSet`
            in the archive.  The FITS approximation transform is never
            decomposed.

        Returns
        -------
        `SkyProjectionSerializationModel`
            Serialized form of the projection.
        """
        pixel_to_sky = archive.serialize_direct(
            "pixel_to_sky", functools.partial(self._pixel_to_sky.serialize, use_frame_sets=use_frame_sets)
        )
        fits_approximation = (
            archive.serialize_direct("fits_approximation", self._fits_approximation.serialize)
            if self._fits_approximation is not None
            else None
        )
        return SkyProjectionSerializationModel(
            pixel_to_sky=pixel_to_sky, fits_approximation=fits_approximation
        )

    @staticmethod
    def _get_archive_tree_type[P: pydantic.BaseModel](
        pointer_type: type[P],
    ) -> type[SkyProjectionSerializationModel[P]]:
        """Return the serialization model type for this object for an archive
        type that uses the given pointer type.
        """
        return SkyProjectionSerializationModel[pointer_type]  # type: ignore

    @staticmethod
    def from_legacy(
        sky_wcs: LegacySkyWcs, pixel_frame: F, pixel_bounds: Bounds | None = None
    ) -> SkyProjection[F]:
        """Construct a transform from a legacy `lsst.afw.geom.SkyWcs`.

        Parameters
        ----------
        sky_wcs : `lsst.afw.geom.SkyWcs`
            Legacy WCS object.
        pixel_frame
            Coordinate frame for the pixel grid.
        pixel_bounds
            The region that bounds valid pixels for this transform.
        """
        fits_approximation: Transform[F, SkyFrame] | None = None
        if (legacy_fits_approximation := sky_wcs.getFitsApproximation()) is not None:
            fits_approximation = Transform(
                pixel_frame,
                SkyFrame.ICRS,
                legacy_fits_approximation.getFrameDict(),
                pixel_bounds,
            )
        return SkyProjection(
            Transform(pixel_frame, SkyFrame.ICRS, sky_wcs.getFrameDict(), pixel_bounds),
            fits_approximation=fits_approximation,
        )

    def to_legacy(self) -> LegacySkyWcs:
        """Convert to a legacy `lsst.afw.geom.SkyWcs` instance."""
        from lsst.afw.geom import SkyWcs as LegacySkyWcs

        try:
            ast_mapping = astshim.FrameDict(self._pixel_to_sky._ast_mapping)
        except TypeError as err:
            err.add_note(
                "Only Projections created by from_legacy and from_fits_wcs "
                "are guaranteed to be convertible to SkyWcs."
            )
            raise
        # SkyWcs requires the pixel frame's domain to be PIXELS, while AST
        # (and hence NDF and from_fits_wcs) uses PIXEL, so rename it in the
        # FrameDict (a deep copy, so this projection itself is unchanged).
        if ast_mapping.hasDomain("PIXEL") and not ast_mapping.hasDomain("PIXELS"):
            saved_current = ast_mapping.current
            ast_mapping.setCurrent("PIXEL")
            ast_mapping.setDomain("PIXELS")
            ast_mapping.current = saved_current
        legacy_wcs = LegacySkyWcs(ast_mapping)
        if self.fits_approximation is not None:
            legacy_wcs = legacy_wcs.copyWithFitsApproximation(self.fits_approximation.to_legacy())
        return legacy_wcs


class SkyProjectionAstropyView(BaseLowLevelWCS, HighLevelWCSMixin):
    """An Astropy-interface view of a `SkyProjection`.

    Parameters
    ----------
    ast_pixel_to_sky
        AST mapping from pixel coordinates to sky coordinates.
    bbox
        Bounding box of the projection, or `None` if unbounded.

    Notes
    -----
    The constructor of this classe is considered a private implementation
    detail; use `SkyProjection.as_astropy` instead.

    This object satisfies the `astropy.wcs.wcsapi.BaseHighLevelWCS` and
    `astropy.wcs.wcsapi.BaseLowLevelWCS` interfaces while evaluating the
    underlying `SkyProjection` itself.  It is *not* an `astropy.wcs.WCS`
    subclass, which is a type that also satisfies those interfaces but
    only supports FITS WCS representations (see `SkyProjection.as_fits_wcs`).
    """

    def __init__(self, ast_pixel_to_sky: astshim.Mapping, bbox: Box | None) -> None:
        self._bbox = bbox
        if bbox is not None:
            ast_pixel_to_sky = astshim.ShiftMap(list(bbox.start.xy)).then(ast_pixel_to_sky)
        self._ast_pixel_to_sky = ast_pixel_to_sky

    def __str__(self) -> str:
        region = str(self._bbox) if self._bbox is not None else "unbounded"
        return f"SkyProjectionAstropyView({region} → ICRS)"

    def __repr__(self) -> str:
        # The bbox shift is baked into the mapping, so pixel (0, 0) is the
        # first array pixel in the view's own (Astropy) convention.
        ra, dec = self.pixel_to_world_values(np.zeros(()), np.zeros(()))
        reference = _format_pixel_sky(SkyCoord(ra=float(ra) * u.rad, dec=float(dec) * u.rad, frame=ICRS))
        lines = ["SkyProjectionAstropyView", "  world axes  : ICRS (ra, dec)"]
        if self._bbox is not None:
            lines.append(f"  array shape : {self._bbox.shape}")
        lines.append(f"  pixel (0, 0): {reference}")
        return "\n".join(lines)

    @property
    def low_level_wcs(self) -> Self:
        return self

    @property
    def array_shape(self) -> YX[int] | None:
        return self._bbox.shape if self._bbox is not None else None

    @property
    def axis_correlation_matrix(self) -> np.ndarray:
        return np.array([[True, True], [True, True]])

    @property
    def pixel_axis_names(self) -> XY[str]:
        return XY("x", "y")

    @property
    def pixel_bounds(self) -> XY[tuple[int, int]] | None:
        # Pixel coordinates of this view are array indices, so the bounds
        # start at zero rather than at the bounding box's start.
        if self._bbox is None:
            return None
        return XY((0, self._bbox.x.size - 1), (0, self._bbox.y.size - 1))

    @property
    def pixel_n_dim(self) -> int:
        return 2

    @property
    def pixel_shape(self) -> XY[int] | None:
        array_shape = self.array_shape
        return array_shape.xy if array_shape is not None else None

    @property
    def serialized_classes(self) -> bool:
        return False

    @property
    def world_axis_names(self) -> tuple[str, str]:
        return ("ra", "dec")

    @property
    def world_axis_object_classes(self) -> dict[str, tuple[type[SkyCoord], tuple[()], dict[str, Any]]]:
        return {"celestial": (SkyCoord, (), {"frame": ICRS, "unit": (u.rad, u.rad)})}

    @property
    def world_axis_object_components(self) -> list[tuple[str, int, str]]:
        return [("celestial", 0, "spherical.lon.radian"), ("celestial", 1, "spherical.lat.radian")]

    @property
    def world_axis_physical_types(self) -> tuple[str, str]:
        return ("pos.eq.ra", "pos.eq.dec")

    @property
    def world_axis_units(self) -> tuple[str, str]:
        return ("rad", "rad")

    @property
    def world_n_dim(self) -> int:
        return 2

    def pixel_to_world_values(self, x: np.ndarray, y: np.ndarray) -> XY[Any]:
        return _ast_apply(self._ast_pixel_to_sky.applyForward, x=x, y=y)

    def world_to_pixel_values(self, ra: np.ndarray, dec: np.ndarray) -> XY[Any]:
        return _ast_apply(self._ast_pixel_to_sky.applyInverse, x=ra, y=dec)


class SkyProjectionSerializationModel[P: pydantic.BaseModel](ArchiveTree):
    """Serialization model for projetions."""

    SCHEMA_NAME: ClassVar[str] = "sky_projection"
    SCHEMA_VERSION: ClassVar[str] = "1.0.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    PUBLIC_TYPE: ClassVar[type] = SkyProjection

    pixel_to_sky: TransformSerializationModel[P] = pydantic.Field(
        description="The transform that maps pixel coordinates to the sky."
    )
    fits_approximation: TransformSerializationModel[P] | None = pydantic.Field(
        default=None,
        description=(
            "An approximation of the pixel-to-sky transform that is exactly representable as a FITS WCS."
        ),
        exclude_if=is_none,
    )

    def deserialize(self, archive: InputArchive[P], **kwargs: Any) -> SkyProjection[Any]:
        """Deserialize a projection from an archive.

        Parameters
        ----------
        archive
            Archive to read from.
        **kwargs
            Unsupported keyword arguments are accepted only to provide better
            error messages (raising `serialization.InvalidParameterError`).
        """
        if kwargs:
            raise InvalidParameterError(f"Unrecognized parameters for Projection: {set(kwargs.keys())}.")
        pixel_to_sky = self.pixel_to_sky.deserialize(archive)
        fits_approximation = (
            self.fits_approximation.deserialize(archive) if self.fits_approximation is not None else None
        )
        return SkyProjection(pixel_to_sky, fits_approximation=fits_approximation)


if TYPE_CHECKING:

    def _test_types() -> None:
        sp = cast(SkyProjection, None)
        sky = cast(SkyCoord, None)

        # sky_to_pixel returns XY[Any] so that callers need no cast regardless
        # of whether sky is scalar or array-shaped.
        assert_type(sp.sky_to_pixel(sky), XY[Any])
