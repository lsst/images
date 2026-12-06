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

__all__ = ("InvalidRegionError", "Polygon", "Region", "RegionDomainError", "RegionSerializationModel")

from typing import TYPE_CHECKING, Any, Literal, Self, assert_type, cast, final, overload

import numpy as np
import numpy.typing as npt
import pydantic
import pydantic_core.core_schema as pcs
import shapely
from pydantic.json_schema import JsonSchemaValue
from shapely.validation import explain_validity

from ._geom import XY, YX, Bounds, Box
from .describe import DescribableMixin, DescribeOptions, Report, ReportField
from .utils import round_half_down, round_half_up

if TYPE_CHECKING:
    from ._geom import Bounds
    from ._transforms import Transform

    try:
        from lsst.afw.geom import Polygon as LegacyPolygon
    except ImportError:
        type LegacyPolygon = Any  # type: ignore[no-redef]


class RegionDomainError(ValueError):
    """Exception raised when a region cannot be transformed, either because
    it lies outside the domain of the transform or because the transformed
    coordinates do not describe a valid region.
    """


class InvalidRegionError(ValueError):
    """Exception raised when a region is constructed from coordinates that do
    not describe a valid region, such as a ring that crosses itself.
    """


class Region(DescribableMixin):
    """A 2-d Euclidean region represented as one or more polygons with
    optional holes.

    Parameters
    ----------
    geometry
        A polygon or multi-polygon from the Shapely library.

    Raises
    ------
    InvalidRegionError
        Raised if ``geometry`` is not a geometrically valid region, as a
        ring that crosses itself is.  Empty regions are valid.
    """

    def __init__(self, geometry: shapely.Polygon | shapely.MultiPolygon) -> None:
        reason = explain_validity(geometry)
        if reason != "Valid Geometry":
            raise InvalidRegionError(f"Region {geometry.wkt} is not valid: {reason}.")
        self._impl = geometry

    @property
    def area(self) -> float:
        """The area of the region (`float`)."""
        return self._impl.area

    @property
    def bbox(self) -> Box:
        """The integer-coordinate bounding box of the region (`Box`).

        Because a `Box` logically contains the entirety of the pixels on its
        boundary, but the centers of those pixels are the numerical values of
        its bounds, the region may contain vertices that are up to 0.5 beyond
        the integer box coordinates in either dimension.
        """
        x_min, y_min, x_max, y_max = self._impl.bounds
        return Box.factory[
            round_half_up(y_min) : round_half_down(y_max) + 1,
            round_half_up(x_min) : round_half_down(x_max) + 1,
        ]

    @property
    def wkt(self) -> str:
        """The 'Well-Known Text' representation of this region (`str`)."""
        return self._impl.wkt

    @staticmethod
    def from_wkt(wkt: str) -> Region:
        """Construct from a 'Well-Known Text' string.

        Parameters
        ----------
        wkt
            Well-Known Text representation of the region.
        """
        impl = shapely.from_wkt(wkt)
        if not isinstance(impl, shapely.Polygon | shapely.MultiPolygon):
            raise ValueError("Only Polygon and MultiPolygon geometries can be converted to Regions.")
        return Region(impl).try_to_polygon()

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this region.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Unused; accepted for interface compatibility.
        """
        return Report(
            type_name="Region",
            summary=self._impl.wkt,
            fields=[
                ReportField(
                    label="wkt",
                    value=self._impl.wkt,
                    repr_value=repr(self._impl.wkt),
                    positional=True,
                )
            ],
        )

    def __repr__(self) -> str:
        return f"Region.from_wkt({self._impl.wkt!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Region):
            return bool(shapely.equals(self._impl, other._impl))
        return NotImplemented

    @overload
    def contains(self, point: XY[int | float] | YX[int | float], /) -> bool: ...

    @overload
    def contains(self, point: XY[npt.ArrayLike] | YX[npt.ArrayLike], /) -> np.ndarray: ...

    @overload
    def contains(self, /, *, x: int | float, y: int | float) -> bool: ...

    @overload
    def contains(self, /, *, x: npt.ArrayLike, y: npt.ArrayLike) -> np.ndarray: ...

    @overload
    def contains(self, other: Polygon, /) -> bool: ...

    def contains(
        self,
        other: Region | XY[Any] | YX[Any] | None = None,
        /,
        *,
        x: Any = None,
        y: Any = None,
    ) -> bool | np.ndarray:
        """Test whether the geometry contains the given points or another
        geometry.

        Parameters
        ----------
        other
            Another geometry, or an `XY` or `YX` coordinate pair, to compare
            to.  Mutually exclusive with ``x`` and ``y``.
        x
            One or more X coordinates to test for containment, as a scalar or
            any array-like.  Results are broadcast against ``y``.
            Mutually exclusive with ``other``.
        y
            One or more Y coordinates to test for containment, as a scalar or
            any array-like.  Results are broadcast against ``x``.
            Mutually exclusive with ``other``.
        """
        match other:
            case None:
                if x is None or y is None:
                    raise TypeError("Pass either a point or both x= and y= to 'Region.contains'.")
            case Region():
                if x is not None or y is not None:
                    raise TypeError("'Region.contains' point argument is mutually exclusive with x= and y=.")
                return self._impl.contains(other._impl)
            case XY() | YX():
                if x is not None or y is not None:
                    raise TypeError("'Region.contains' point argument is mutually exclusive with x= and y=.")
                x, y = other.x, other.y
            case _:
                raise TypeError(f"Unexpected positional argument type: {type(other)!r}.")
        return shapely.contains_xy(self._impl, x=x, y=y)

    def intersects(self, other: Region) -> bool:
        """Test whether the intersection of this region with another would
        succeed.

        Parameters
        ----------
        other
            The other region to compare to.
        """
        return self._impl.intersects(other._impl)

    @overload
    def intersection(self, other: Region) -> Region: ...

    @overload
    def intersection(self, other: Box) -> Region | Box: ...

    @overload
    def intersection(self, other: Bounds) -> Bounds: ...

    def intersection(self, other: Bounds) -> Bounds:
        """Compute the intersection of this region with a `Bounds` object.

        Notes
        -----
        Because `Region` implements the `Bounds` interface, its intersections
        need to support all other `Bounds` objects.  This is not true of other
        `Region` point-set operations like `union` and `difference`.

        Parameters
        ----------
        other
            Bounds to intersect with this region.
        """
        from ._concrete_bounds import _intersect_region

        return _intersect_region(self, other)

    def union(self, other: Region) -> Region:
        """Compute the point-set union of this region with another.

        Parameters
        ----------
        other
            Region to union with this one.
        """
        impl = shapely.union(self._impl, other._impl)
        assert isinstance(impl, shapely.Polygon | shapely.MultiPolygon), (
            "A union of Polygons and MultiPolygons should be one of those."
        )
        return Region(impl).try_to_polygon()

    def difference(self, other: Region) -> Region:
        """Compute the point-set difference of this region with another.

        Parameters
        ----------
        other
            Region to subtract from this one.
        """
        impl = shapely.difference(self._impl, other._impl)
        assert isinstance(impl, shapely.Polygon | shapely.MultiPolygon), (
            "A difference of Polygons and MultiPolygons should be one of those."
        )
        return Region(impl).try_to_polygon()

    def dilated_by(self, padding: float) -> Region:
        """Return a new region padded by the given distance on all sides.

        Edges move parallel to themselves, so padding the polygon of a `Box`
        gives the polygon of the padded box.

        Parameters
        ----------
        padding
            Distance to move the edges outward; a negative value moves them
            inward.

        Returns
        -------
        `Region`
            The padded region, as a `Polygon` if it is a single polygon with
            no holes.
        """
        impl = shapely.buffer(self._impl, padding, join_style="mitre")
        assert isinstance(impl, shapely.Polygon | shapely.MultiPolygon), (
            "Padding Polygons and MultiPolygons should give one of those."
        )
        return Region(impl).try_to_polygon()

    def convex_hull(self) -> Polygon:
        """Return the smallest convex polygon that contains the region.

        Returns
        -------
        `Polygon`
            The convex hull, a single polygon with no holes even when the
            region has several pieces or holes.

        Raises
        ------
        ValueError
            Raised if the region has no area.
        """
        impl = shapely.convex_hull(self._impl)
        if not isinstance(impl, shapely.Polygon):
            raise ValueError(f"Region {self} has no area, so it has no convex hull.")
        result = Region(impl).try_to_polygon()
        assert isinstance(result, Polygon), "A convex hull should have no holes."
        return result

    def segmentize(self, max_length: float) -> Self:
        """Return an equivalent region with any segments longer than the given
        size subdivided.

        Parameters
        ----------
        max_length
            Maximum length of any segment in the returned region.
        """
        # Segmenting a region shouldn't change its topology, and hence
        # shouldn't change its type, but shapely isn't typed precisely enough
        # to guarantee that.
        return cast(Self, Region(self._impl.segmentize(max_length)).try_to_polygon())

    def prepare(self) -> Self:
        """Optimize this object for repeated comparisons with other regions.

        This method operates in-place and returns ``self`` as a convenience.
        """
        shapely.prepare(self._impl)
        return self

    def try_to_polygon(self) -> Region:
        """If the underlying geometry is a single polygon with no holes,
        return a `Polygon` instance holding it.

        In all other cases ``self`` is returned.
        """
        impl = self._impl
        if isinstance(impl, shapely.MultiPolygon) and len(impl.geoms) == 1:
            impl = impl.geoms[0]
        if isinstance(impl, shapely.Polygon) and not impl.interiors:
            vertices = np.array(impl.exterior.coords)
            return Polygon(x_vertices=vertices[:, 0], y_vertices=vertices[:, 1])
        return self

    def try_to_box(self) -> Region | Box:
        """If the underlying geometry is a rectangle that fully covers integer
        pixels (i.e. has all vertices at half-integer positions), return the
        equivalent `Box`.

        In all other cases ``self`` is returned.
        """
        if Polygon.from_box(self.bbox) == self:
            return self.bbox
        return self

    def to_shapely(self) -> shapely.Polygon | shapely.MultiPolygon:
        """Convert to a `shapely.Polygon` or `shapely.MultiPolygon` object."""
        return self._impl

    def transform(self, transform: Transform[Any, Any]) -> Region:
        """Transform the coordinates of the region, returning a new one.

        Parameters
        ----------
        transform
            Coordinate transform to apply (in the forward direction).

        Returns
        -------
        `Region`
            The transformed region, as a `Polygon` if it is a single polygon
            with no holes.

        Raises
        ------
        RegionDomainError
            Raised if any transformed vertex is not finite, as happens when
            the region lies outside the domain of a projection, or if the
            transformed coordinates do not describe a valid region, as a
            singular or folding transform produces.

        Notes
        -----
        This applies the transform to all vertices, assuming that the
        transform is close enough to affine that the topology of the geometry
        does not change and straight-line edges do not need to be subsampled.
        The validity of the result is what confirms that assumption.
        """

        def wrapper(x: np.ndarray, y: np.ndarray) -> XY[np.ndarray]:
            result = transform.apply_forward(x=x, y=y)
            if not (np.isfinite(result.x).all() and np.isfinite(result.y).all()):
                raise RegionDomainError(f"Region {self} transforms to non-finite coordinates.")
            return result

        try:
            transformed = shapely.transform(
                # Shapely overloads are not annotated rigorously
                self._impl,
                wrapper,  # type: ignore[arg-type]
                interleaved=False,
            )
            return Region(transformed).try_to_polygon()
        except InvalidRegionError as err:
            raise RegionDomainError(f"Region {self} transforms to an invalid region.") from err

    def serialize(self) -> RegionSerializationModel:
        """Serialize the region to a Pydantic model.

        Region serialization uses a subset of the GeoJSON specification (IETF
        RFC 7946).
        """
        return RegionSerializationModel.model_validate_json(shapely.to_geojson(self._impl))

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: pydantic.GetCoreSchemaHandler
    ) -> pcs.CoreSchema:
        from_model_schema = pcs.chain_schema(
            [
                handler(RegionSerializationModel),
                pcs.no_info_plain_validator_function(RegionSerializationModel.deserialize),
            ]
        )
        return pcs.json_or_python_schema(
            json_schema=from_model_schema,
            python_schema=pcs.union_schema([pcs.is_instance_schema(cls), from_model_schema]),
            serialization=pcs.plain_serializer_function_ser_schema(cls.serialize),
        )

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: pcs.CoreSchema, handler: pydantic.GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        return handler(RegionSerializationModel.__pydantic_core_schema__)


@final
class Polygon(Region):
    """A simple 2-d polygon in Euclidean coordinates, with no holes.

    Parameters
    ----------
    x_vertices
        The x coordinates of the vertices of the polygon.
    y_vertices
        The y coordinate of the vertices of the polygon.

    Raises
    ------
    InvalidRegionError
        Raised if the vertices do not describe a valid polygon, as vertices
        crossing themselves do.
    """

    def __init__(self, *, x_vertices: npt.ArrayLike, y_vertices: npt.ArrayLike) -> None:
        vertices = np.stack(
            [np.asarray(x_vertices).flat, np.asarray(y_vertices).flat], dtype=np.float64
        ).transpose()
        # Shapely rings repeat their first vertex at the end, so dropping a
        # repeated last vertex keeps one entry per corner however the polygon
        # was made -- including by Region.transform and from_legacy.
        if len(vertices) > 1 and np.array_equal(vertices[0], vertices[-1]):
            vertices = vertices[:-1]
        vertices.flags.writeable = False
        self._vertices = vertices
        super().__init__(shapely.Polygon(vertices))

    @staticmethod
    def from_box(box: Box) -> Polygon:
        """Construct from an integer-coordinate box.

        Parameters
        ----------
        box
            Integer-coordinate box to convert to a polygon.

        Notes
        -----
        Because the integer min and max coordinates of the box are
        interpreted as pixel centers, these are expanded by 0.5 on all sides
        before using them to form the polygon vertices.
        """
        return Polygon(
            x_vertices=[box.x.min - 0.5, box.x.min - 0.5, box.x.max + 0.5, box.x.max + 0.5],
            y_vertices=[box.y.min - 0.5, box.y.max + 0.5, box.y.max + 0.5, box.y.min - 0.5],
        )

    @property
    def n_vertices(self) -> int:
        """The number of vertices in the polygon."""
        return self._vertices.shape[0]

    @property
    def x_vertices(self) -> np.ndarray:
        """The x coordinates of the vertices of the polygon.

        There is one entry per corner: a vertex repeating the first one to
        close the ring is dropped.

        This is a read-only array; polygons are immutable.
        """
        return self._vertices[:, 0]

    @property
    def y_vertices(self) -> np.ndarray:
        """The y coordinates of the vertices of the polygon.

        This is a read-only array; polygons are immutable.
        """
        return self._vertices[:, 1]

    @property
    def is_ccw(self) -> bool:
        """Whether the vertices run counter-clockwise (`bool`)."""
        assert isinstance(self._impl, shapely.Polygon), "A Polygon holds a single polygon."
        return bool(self._impl.exterior.is_ccw)

    @property
    def centroid(self) -> XY[float]:
        """The centroid of the polygon (`XY` [`float`])."""
        c = self._impl.centroid
        return XY(x=c.x, y=c.y)

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this polygon.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Unused; accepted for interface compatibility.
        """
        return Report(
            type_name="Polygon",
            summary=self._impl.wkt,
            fields=[
                ReportField(label="x_vertices", value=self.x_vertices, repr_value=repr(self.x_vertices)),
                ReportField(label="y_vertices", value=self.y_vertices, repr_value=repr(self.y_vertices)),
            ],
        )

    def __repr__(self) -> str:
        return f"Polygon(x_vertices={self.x_vertices!r}, y_vertices={self.y_vertices!r})"

    def transform(self, transform: Transform[Any, Any]) -> Polygon:
        # Docstring inherited.
        result = super().transform(transform)
        assert isinstance(result, Polygon), "Transforming a polygon should not change its topology."
        return result

    @staticmethod
    def from_legacy(legacy: LegacyPolygon) -> Polygon:
        """Convert from a legacy `lsst.afw.geom.Polygon` instance.

        Parameters
        ----------
        legacy
            Legacy `lsst.afw.geom.Polygon` to convert.
        """
        vertices = legacy.getVertices()
        x_vertices = np.zeros(len(vertices), dtype=np.float64)
        y_vertices = np.zeros(len(vertices), dtype=np.float64)
        for n, point in enumerate(vertices):
            x_vertices[n] = point.x
            y_vertices[n] = point.y
        return Polygon(x_vertices=x_vertices, y_vertices=y_vertices)

    def to_legacy(self) -> LegacyPolygon:
        """Convert to a legacy `lsst.afw.geom.Polygon` instance."""
        from lsst.afw.geom import Polygon as LegacyPolygon
        from lsst.geom import Point2D

        return LegacyPolygon([Point2D(x, y) for x, y in zip(self.x_vertices, self.y_vertices)])


class RegionSerializationModel(pydantic.BaseModel):
    """Serialization model for `Region` and `Polygon`.

    This model is a subset of the GeoJSON specification (IETF RFC 7946).
    """

    type: Literal["Polygon", "MultiPolygon"] = pydantic.Field(description="Geometry type.")

    coordinates: list[list[tuple[float, float] | list[tuple[float, float]]]] = pydantic.Field(
        description="Vertices of the polygon or polygons."
    )

    def deserialize(self) -> Region:
        """Deserialize into a `Region` (a `Polygon`, if possible)."""
        region_impl = shapely.from_geojson(self.model_dump_json())
        assert isinstance(region_impl, shapely.Polygon | shapely.MultiPolygon), (
            "Other geometry types are not used."
        )
        return Region(region_impl).try_to_polygon()


if TYPE_CHECKING:

    def _test_types() -> None:
        region = Region(shapely.Point(0, 0).buffer(1.0))
        arr = np.zeros(3)

        # Region satisfies the Bounds Protocol.
        bounds: Bounds = region

        # Region.contains: XY/YX, scalar, array-like
        assert_type(region.contains(x=1.0, y=2.0), bool)
        assert_type(region.contains(x=arr, y=arr), np.ndarray)
        assert_type(region.contains(XY(1.0, 2.0)), bool)
        assert_type(region.contains(YX(2.0, 1.0)), bool)
        assert_type(region.contains(XY(arr, arr)), np.ndarray)
        assert_type(region.contains(YX(arr, arr)), np.ndarray)

        # Via the Bounds Protocol view, same signatures hold.
        assert_type(bounds.contains(x=1, y=1), bool)
        assert_type(bounds.contains(x=arr, y=arr), np.ndarray)
        assert_type(bounds.contains(XY(1, 1)), bool)
        assert_type(bounds.contains(YX(1, 1)), bool)
        assert_type(bounds.contains(XY(arr, arr)), np.ndarray)
        assert_type(bounds.contains(YX(arr, arr)), np.ndarray)
