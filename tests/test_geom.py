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

import pickle
from typing import get_overloads, get_type_hints

import astropy.units as u
import astropy.wcs
import numpy as np
import pydantic
import pytest
from astropy.coordinates import Angle, SkyCoord

from lsst.images import (
    XY,
    YX,
    Bounds,
    Box,
    GeneralFrame,
    Interval,
    NoOverlapError,
    SerializableXY,
    SerializableYX,
    SkyProjection,
)
from lsst.images.tests import assert_values_equal, check_bounds_contains_broadcasting

try:
    import galsim

    HAVE_GALSIM = True
except ImportError:
    HAVE_GALSIM = False

skip_no_galsim = pytest.mark.skipif(not HAVE_GALSIM, reason="galsim is not installed")


class IntervalModel(pydantic.BaseModel):
    """Test Pydantic model with an Interval."""

    interval1: Interval
    interval2: Interval


class BoxModel(pydantic.BaseModel):
    """Test Pydantic model with a box."""

    box: Box


class PairModel(pydantic.BaseModel):
    """Test Pydantic model with XY and YX pairs."""

    xy: SerializableXY[float]
    yx: SerializableYX[int]
    bare: XY


def _assert_type_hints_resolve(obj: object) -> None:
    """Assert that runtime annotations and overload annotations resolve."""
    get_type_hints(obj)
    for overload in get_overloads(obj):
        get_type_hints(overload)


def test_yx() -> None:
    """Test YX."""
    yx = YX(5, 7)
    assert yx == (5, 7)
    assert yx.y == 5
    assert yx.x == 7

    def _plus_one(v: int) -> int:
        return v + 1

    new = yx.map(_plus_one)
    assert new == (6, 8)

    xy = yx.xy
    assert xy == (7, 5)


def test_xy() -> None:
    """Test XY."""
    xy = XY(5, 7)
    assert xy == (5, 7)
    assert xy.y == 7
    assert xy.x == 5

    def _plus_one(v: int) -> int:
        return v + 1

    new = xy.map(_plus_one)
    assert new == (6, 8)

    yx = xy.yx
    assert yx == (7, 5)


def test_interval_constructor() -> None:
    """Test simple Interval construction and arithmetic."""
    i = Interval(start=1, stop=10)
    assert i.start == 1
    assert i.stop == 10
    assert i.min == 1
    assert i.max == 9
    assert i.size == 9
    assert i.center == 5.0
    assert Interval(1, 10) == i

    assert str(i) == "1:10"

    shifted = i + 10
    assert shifted.start == 11
    assert shifted.stop == 20

    shifted = i - 10
    assert shifted.start == -9
    assert shifted.stop == 0

    assert shifted == i - 10
    assert shifted != i

    sized = Interval.from_size(10)
    assert sized == Interval(0, 10)
    sized = Interval.from_size(10, 5)
    assert sized == Interval(5, 15)

    h = Interval.hull(2, -1, 3, 6)
    assert h == Interval(start=-1, stop=7)
    h2 = Interval.hull(h, 3, 40, Interval(start=-10, stop=2))
    assert h2 == Interval(start=-10, stop=41)


def test_interval_contains() -> None:
    """Test containment."""
    i = Interval(start=1, stop=10)
    assert 5 in i
    assert 10 not in i

    i2 = Interval(start=2, stop=4)
    assert i.contains(i2)

    i3 = Interval(start=-1, stop=5)
    assert not i.contains(i3)

    assert i3.contains(2.5)

    containment = i3.contains(np.array([-2, -1, 0, 1, 2, 3, 4, 5, 6]))
    assert list(containment) == [False, True, True, True, True, True, True, False, False]

    inter = i2.intersection(i)
    assert inter == Interval(start=2, stop=4), f"Intersection of {i2} with {i}"
    with pytest.raises(NoOverlapError):
        i.intersection(Interval.factory[20:30])
    assert i != []


def test_interval_contains_broadcasting() -> None:
    """Test that Interval.contains accepts array-like inputs and broadcasts."""
    interval = Interval(start=2, stop=8)
    # One point outside each end, one on each boundary, one in the interior.
    xs = np.array(
        [
            interval.start - 1,
            interval.start,
            (interval.start + interval.stop) // 2,
            interval.stop - 1,
            interval.stop,
        ]
    )
    expected_1d = np.array([interval.contains(int(x)) for x in xs])
    # 1-D ndarray.
    np.testing.assert_array_equal(interval.contains(xs), expected_1d)
    # list input (array-like).
    np.testing.assert_array_equal(interval.contains(xs.tolist()), expected_1d)
    # 2-D array: same values reshaped to (len, 1).
    np.testing.assert_array_equal(interval.contains(xs.reshape(-1, 1)), expected_1d.reshape(-1, 1))


def test_runtime_type_hints_resolve() -> None:
    """Public geometry annotations can be resolved at runtime."""
    _assert_type_hints_resolve(Interval.contains)
    _assert_type_hints_resolve(Box.contains)
    _assert_type_hints_resolve(Bounds.contains)


def test_interval_slice() -> None:
    """Test Interval construction and subsetting with slice notation."""
    i = Interval.factory[3:20]
    assert i.start == 3
    assert i.stop == 20
    assert i.absolute[::] == i
    assert i.local[::] == i

    subset = i.absolute[5:10]
    assert subset.start == 5
    assert subset.stop == 10

    subset = i.local[5:10]
    assert subset.start == 8
    assert subset.stop == 13

    subset = i.absolute[:10]
    assert subset.start == 3
    assert subset.stop == 10

    subset = i.local[:10]
    assert subset.start == 3
    assert subset.stop == 13

    subset = i.absolute[10:]
    assert subset.start == 10
    assert subset.stop == 20

    subset = i.local[10:]
    assert subset.start == 13
    assert subset.stop == 20

    subset = i.local[3:-2]
    assert subset.start == 6
    assert subset.stop == 18

    subset = i.local[-5:-2]
    assert subset.start == 15
    assert subset.stop == 18

    with pytest.raises(IndexError):
        i.absolute[:30]

    # It might seem surprising that this does not raise, but it's exactly
    # what what list(range(3, 20))[:30] does:
    subset = i.local[:30]
    assert subset.start == 3
    assert subset.stop == 20

    with pytest.raises(IndexError):
        i.absolute[30:]

    with pytest.raises(IndexError):
        i.local[30:]

    with pytest.raises(IndexError):
        i.absolute[-1:10]

    with pytest.raises(IndexError):
        i.local[-1:10]

    with pytest.raises(ValueError, match="non-unit step"):
        i.absolute[::2]

    with pytest.raises(ValueError, match="non-unit step"):
        i.local[::2]

    with pytest.raises(ValueError, match="non-unit step"):
        Interval.factory[1:2:2]


def test_interval_usage() -> None:
    """Test using intervals."""
    i = Interval(start=1, stop=10)
    d = i.dilated_by(5)
    assert d == Interval(start=-4, stop=15)

    s = i.slice_within(Interval(start=-1, stop=12))
    assert s.start == 2
    assert s.stop == 11

    with pytest.raises(IndexError):
        i.slice_within(Interval(start=3, stop=5))

    val = i.linspace()
    assert_values_equal(val, np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]))
    val = i.linspace(step=2.0)
    assert_values_equal(val, np.array([1.0, 3.0, 5.0, 7.0, 9.0]))
    val = i.linspace(n=3)
    assert_values_equal(val, np.array([1.0, 5.0, 9.0]))
    with pytest.raises(TypeError):
        i.linspace(n=2, step=3.0)

    assert list(i.range) == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    val = i.arange
    assert_values_equal(val, np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]))


def test_interval_pydantic() -> None:
    """Test roundtrip through pydantic serialization."""
    i1 = Interval(start=2, stop=5)
    i2 = Interval(start=-5, stop=10)
    model = IntervalModel(interval1=i1, interval2=i2)
    j_str = model.model_dump_json()
    jmodel = IntervalModel.model_validate_json(j_str)
    assert jmodel == model
    assert jmodel.interval1 == i1


def test_xy_yx_pydantic() -> None:
    """Test that XY and YX serialize as dicts keyed by dimension name."""
    model = PairModel(xy=XY(x=1.5, y=2.5), yx=YX(y=3, x=4), bare=XY(x=0.5, y=1))
    data = model.model_dump()
    assert data == {
        "xy": {"x": 1.5, "y": 2.5},
        "yx": {"y": 3, "x": 4},
        "bare": {"x": 0.5, "y": 1},
    }

    roundtripped = PairModel.model_validate_json(model.model_dump_json())
    assert roundtripped == model
    assert isinstance(roundtripped.xy, XY)
    assert isinstance(roundtripped.yx, YX)
    assert roundtripped.yx.y == 3
    assert roundtripped.yx.x == 4

    json_schema = PairModel.model_json_schema()

    def resolve(node: dict) -> dict:
        while "$ref" in node:
            node = json_schema["$defs"][node["$ref"].rsplit("/", 1)[-1]]
        return node

    xy_object, xy_array = (resolve(s) for s in json_schema["properties"]["xy"]["anyOf"])
    assert xy_object["type"] == "object"
    assert set(xy_object["required"]) == {"x", "y"}
    assert xy_object["properties"]["x"]["type"] == "number"
    assert xy_array == {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
    yx_object, yx_array = (resolve(s) for s in json_schema["properties"]["yx"]["anyOf"])
    assert yx_object["type"] == "object"
    assert set(yx_object["required"]) == {"x", "y"}
    assert yx_object["properties"]["y"]["type"] == "integer"
    assert yx_array == {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}


def test_xy_yx_pydantic_array_form() -> None:
    """Test that the array serialization emitted before the object form was
    introduced still validates, in both JSON and Python mode (already-parsed
    JSON is validated as Python objects when reading archives).
    """
    from_json = PairModel.model_validate_json('{"xy": [1.5, 2.5], "yx": [3, 4], "bare": [0.5, 1.0]}')
    assert from_json.xy == XY(x=1.5, y=2.5)
    assert from_json.yx == YX(y=3, x=4)
    from_python = PairModel.model_validate({"xy": [1.5, 2.5], "yx": [3, 4], "bare": [0.5, 1.0]})
    assert from_python == from_json

    # The array form is restricted to lists so that a transposed pair (XY
    # and YX are both tuples) fails to validate rather than silently
    # swapping its elements.
    with pytest.raises(pydantic.ValidationError):
        PairModel(xy=YX(y=2.5, x=1.5), yx=YX(y=3, x=4), bare=XY(x=0.5, y=1.0))


def test_interval_pickle() -> None:
    """Test pickle roundtrip."""
    i = Interval(start=5, stop=10)
    d = pickle.dumps(i)
    copy = pickle.loads(d)
    assert copy == i


def test_box_constructor() -> None:
    """Test Box construction and factory methods."""
    y = Interval(-5, 5)
    x = Interval(32, 64)
    box = Box(y, x)

    assert box.start == YX(-5, 32)
    assert box.shape == YX(10, 32)
    assert box.area == 320
    assert box.x == x
    assert box.y == y
    assert box != []

    box2 = Box.factory[-5:5, 32:64]
    assert box2 == box

    sbox = Box.from_shape((10, 5))
    assert sbox == Box.factory[0:10, 0:5]
    sbox = Box.from_shape((10, 5), start=(2, 3))
    assert sbox == Box.factory[2:12, 3:8]

    sbox = Box.from_shape(YX(10, 5))
    assert sbox == Box.factory[0:10, 0:5]
    sbox = Box.from_shape((10, 5), start=YX(2, 3))
    assert sbox == Box.factory[2:12, 3:8]

    sbox = Box.from_shape(XY(5, 10))
    assert sbox == Box.factory[0:10, 0:5]
    sbox = Box.from_shape((10, 5), start=XY(3, 2))
    assert sbox == Box.factory[2:12, 3:8]

    with pytest.raises(TypeError):
        Box.from_shape(42)
    with pytest.raises(ValueError, match="Invalid sequence for shape"):
        Box.from_shape([42])
    with pytest.raises(ValueError, match="Invalid sequence for start"):
        Box.from_shape([42, 33], start=[1, 2, 3])

    box = Box.factory[1:2, -1:1]
    grown = box.dilated_by(2)
    assert grown == Box.factory[-1:4, -3:3]


def test_box_constructor_type_checking() -> None:
    """Verify that the Box constructor rejects non-Interval arguments."""
    y = Interval(-5, 5)
    x = Interval(32, 64)
    with pytest.raises(TypeError, match="Interval"):
        Box((-5, 5), (32, 64))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Interval"):
        Box(slice(-5, 5), slice(32, 64))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Interval"):
        Box(-5, 32)  # type: ignore[arg-type]
    # Each argument is checked, not just the first.
    with pytest.raises(TypeError, match="Interval"):
        Box(y, (32, 64))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Interval"):
        Box((-5, 5), x)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Interval"):
        Box(y=y, x=(32, 64))  # type: ignore[arg-type]


def test_box_contains() -> None:
    """Test box containment against other boxes and points."""
    box = Box.factory[0:20, 10:40]

    assert box.contains(Box.factory[4:10, 20:25])
    assert not box.contains(Box.factory[4:10, 35:45])
    assert box.contains(y=4, x=15)
    assert not box.contains(x=4, y=15)

    contains = box.contains(
        # Half pixel leeway.
        x=np.array([-1, 10, 20, 30, 40, 41]),
        y=np.array([-1, 5, 19, 20, 20, 20]),
    )
    assert list(contains) == [False, True, True, False, False, False]

    with pytest.raises(TypeError):
        box.contains(box, x=3, y=2)
    with pytest.raises(TypeError):
        box.contains()


def test_box_contains_xy_yx() -> None:
    """Verify that Box.contains accepts XY and YX positional arguments."""
    box = Box.factory[0:20, 10:40]
    # Scalar XY and YX — results must match the keyword form.
    assert box.contains(XY(x=15, y=4)) == box.contains(x=15, y=4)
    assert box.contains(YX(y=4, x=15)) == box.contains(x=15, y=4)
    assert not box.contains(XY(x=4, y=15))
    assert not box.contains(YX(y=15, x=4))
    # Array XY and YX.
    xv = np.array([-1, 10, 20, 30, 40, 41])
    yv = np.array([-1, 5, 19, 20, 20, 20])
    np.testing.assert_array_equal(box.contains(XY(xv, yv)), box.contains(x=xv, y=yv))
    np.testing.assert_array_equal(box.contains(YX(yv, xv)), box.contains(x=xv, y=yv))
    # Mixing positional point with keyword x= or y= must raise TypeError.
    with pytest.raises(TypeError):
        box.contains(XY(x=15, y=4), x=15)
    with pytest.raises(TypeError):
        box.contains(YX(y=4, x=15), y=4)


def test_box_contains_broadcasting() -> None:
    """Test that Box.contains broadcasts like a numpy ufunc."""
    check_bounds_contains_broadcasting(Box.factory[0:20, 10:40])


def test_box_padded() -> None:
    """Test Box.padded with isotropic and per-axis padding."""
    box = Box.factory[0:10, 20:30]
    assert box.padded(3) == Box.factory[-3:13, 17:33]
    assert box.padded(XY(x=4, y=1)) == Box.factory[-1:11, 16:34]
    assert box.padded(YX(y=1, x=4)) == Box.factory[-1:11, 16:34]


def test_box_hull() -> None:
    """Test Box.hull over boxes, points, and separate coordinate iterables."""
    assert Box.hull(Box.factory[0:10, 0:10], Box.factory[5:15, 20:25]) == Box.factory[0:15, 0:25]
    # Single points are treated as one-pixel-wide boxes.
    assert Box.hull(XY(x=1, y=2), XY(x=5, y=7)) == Box.factory[2:8, 1:6]
    assert Box.hull(Box.factory[0:2, 0:2], YX(y=10, x=-3)) == Box.factory[0:11, -3:2]
    assert Box.hull(XY(x=0, y=0), x=[-1, 4], y=[3, 9]) == Box.factory[0:10, -1:5]


def test_box_intersection() -> None:
    """Test box intersection."""
    box1 = Box.factory[0:20, 30:50]
    box2 = Box.factory[10:30, 40:42]
    assert box1.intersection(box2) == Box.factory[10:20, 40:42]
    with pytest.raises(NoOverlapError):
        box1.intersection(Box.factory[50:70, -10:-5])


def test_intersection_bounds_str_repr() -> None:
    """IntersectionBounds str reuses operand str; repr stays eval-ish."""
    from lsst.images._intersection_bounds import IntersectionBounds

    inter = IntersectionBounds(Box.factory[0:10, 0:20], Box.factory[5:15, 5:25])
    assert str(inter) == "([y=0:10, x=0:20]) ∩ ([y=5:15, x=5:25])"
    assert repr(inter) == (
        "IntersectionBounds(a=Box(y=Interval(start=0, stop=10), x=Interval(start=0, stop=20)), "
        "b=Box(y=Interval(start=5, stop=15), x=Interval(start=5, stop=25)))"
    )


def test_box_slicing() -> None:
    """Test slicing."""
    box = Box.factory[:10, :20]
    sbox = box.absolute[4:6, :3]
    assert sbox == Box.factory[4:6, 0:3]
    sbox = box.local[4:6, :3]
    assert sbox == Box.factory[4:6, 0:3]
    sbox = box.absolute[4:, 5:]
    assert sbox == Box.factory[4:10, 5:20]
    sbox = box.local[4:, 5:]
    assert sbox == Box.factory[4:10, 5:20]
    sbox = box.absolute[XY(slice(5, None), slice(4, None))]
    assert sbox == Box.factory[4:10, 5:20]
    sbox = box.local[XY(slice(5, None), slice(4, None))]
    assert sbox == Box.factory[4:10, 5:20]

    assert Box.factory[4:10, -1:2] == Box.factory[XY(slice(-1, 2), slice(4, 10))]

    slices = sbox.slice_within(box)
    assert slices.x.start == 5
    assert slices.y.start == 4
    assert slices.x.stop == 20
    assert slices.y.stop == 10

    slices = Box.factory[:5, 110:119].slice_within(Box.factory[-15:12, 90:120])
    assert slices.x.start == 20
    assert slices.y.start == 15
    assert slices.x.stop == 29
    assert slices.y.stop == 20

    with pytest.raises(IndexError):
        box.absolute[-1:5, 3:]
    with pytest.raises(IndexError):
        box.local[-1:5, 3:]
    with pytest.raises(TypeError):
        box.absolute[3:5, :5, 4:]
    with pytest.raises(TypeError):
        box.local[3:5, :5, 4:]
    with pytest.raises(TypeError):
        Box.factory[3:5, :6, 4:]


def test_box_mesh() -> None:
    """Test grid creation."""
    box = Box.factory[0:2, 0:3]

    grid = box.meshgrid()
    assert_values_equal(grid.x, np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]]))
    assert_values_equal(grid.y, np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))

    grid = box.meshgrid(2)
    assert_values_equal(grid.x, np.array([[0.0, 2.0], [0.0, 2.0]]))
    assert_values_equal(grid.y, np.array([[0.0, 0.0], [1.0, 1.0]]))

    grid = box.meshgrid([2, 1])
    assert_values_equal(grid.x, np.array([[0.0, 2.0]]))
    assert_values_equal(grid.y, np.array([[0.0, 0.0]]))

    grid = box.meshgrid(XY(2, 1))
    assert_values_equal(grid.x, np.array([[0.0, 2.0]]))
    assert_values_equal(grid.y, np.array([[0.0, 0.0]]))

    grid = box.meshgrid(YX(1, 2))
    assert_values_equal(grid.x, np.array([[0.0, 2.0]]))
    assert_values_equal(grid.y, np.array([[0.0, 0.0]]))

    grid = box.meshgrid(step=3)
    assert_values_equal(grid.x, np.array([[0.0]]))
    assert_values_equal(grid.y, np.array([[0.0]]))

    with pytest.raises(TypeError):
        box.meshgrid(2, step=3)

    with pytest.raises(ValueError, match="Unexpected values for n"):
        box.meshgrid("n")


def test_box_boundary() -> None:
    """Test we can find the boundary."""
    box = Box.factory[-1:9, 7:15]
    corners = list(box.boundary())
    assert corners[0] == (-1, 7)
    assert corners[1] == (-1, 14)
    assert corners[2] == (8, 14)
    assert corners[3] == (8, 7)


def test_box_pydantic() -> None:
    """Test roundtrip through pydantic serialization."""
    box = Box.factory[-1:1, 5:10]
    model = BoxModel(box=box)
    j_str = model.model_dump_json()
    jmodel = BoxModel.model_validate_json(j_str)
    assert jmodel == model
    assert jmodel.box == box


def test_box_pickle() -> None:
    """Test pickle roundtrip."""
    box = Box.factory[-1:1, 5:10]
    d = pickle.dumps(box)
    copy = pickle.loads(d)
    assert copy == box


def test_box_from_float_bounds() -> None:
    """Test Box.from_float_bounds rounds outward to integer pixel bounds."""
    # x in [4.6, 9.4], y in [2.6, 5.4] -> box [3:6, 5:10] in [y, x].
    box = Box.from_float_bounds(x_min=4.6, x_max=9.4, y_min=2.6, y_max=5.4)
    assert box == Box.factory[3:6, 5:10]


def _make_sky_projection() -> SkyProjection:
    """Build a gnomonic sky projection with 0.1 arcsec pixels.

    The tangent point (12, 13) deg is at 0-based pixel (x=5, y=6).
    """
    wcs = astropy.wcs.WCS(naxis=2)
    # FITS CRPIX is 1-based, so CRPIX (6, 7) is 0-based pixel (x=5, y=6).
    wcs.wcs.crpix = [6.0, 7.0]
    wcs.wcs.crval = [12.0, 13.0]
    scale = 0.1 / 3600.0
    wcs.wcs.cd = [[-scale, 0.0], [0.0, scale]]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return SkyProjection.from_fits_wcs(wcs, GeneralFrame(unit=u.pix))


def test_box_from_sky_circle() -> None:
    """Test Box.from_sky_circle encloses a circular sky region in pixels."""
    sky_projection = _make_sky_projection()

    # A 1 arcsec circle is ~10 pixels in radius at 0.1 arcsec per pixel.
    # Centered on the tangent point at pixel (x=5, y=6), it spans
    # x [-5, 15] and y [-4, 16].
    box = Box.from_sky_circle(
        sky_projection, SkyCoord(ra=12.0 * u.deg, dec=13.0 * u.deg, frame="icrs"), Angle(1.0 * u.arcsec)
    )
    assert box == Box.factory[-4:17, -5:16]

    # A center offset by +5 arcsec in dec and -5 arcsec in RA lands at
    # (x=53.7, y=56); the RA offset scales by cos(dec).
    box = Box.from_sky_circle(
        sky_projection,
        SkyCoord(ra=12.0 * u.deg - 5.0 * u.arcsec, dec=13.0 * u.deg + 5.0 * u.arcsec, frame="icrs"),
        Angle(1.0 * u.arcsec),
    )
    assert box == Box.factory[46:67, 44:65]

    # The center may be given in any frame; it is transformed to ICRS, so the
    # same physical point expressed in galactic coordinates gives the same box.
    galactic_center = SkyCoord(ra=12.0 * u.deg, dec=13.0 * u.deg, frame="icrs").galactic
    box = Box.from_sky_circle(sky_projection, galactic_center, Angle(1.0 * u.arcsec))
    assert box == Box.factory[-4:17, -5:16]

    # Non-scalar center and radius are rejected.
    with pytest.raises(ValueError, match="scalar SkyCoord"):
        Box.from_sky_circle(
            sky_projection,
            SkyCoord(ra=[12.0, 12.1] * u.deg, dec=[13.0, 13.1] * u.deg, frame="icrs"),
            Angle(1.0 * u.arcsec),
        )
    with pytest.raises(ValueError, match="scalar Angle"):
        Box.from_sky_circle(
            sky_projection,
            SkyCoord(ra=12.0 * u.deg, dec=13.0 * u.deg, frame="icrs"),
            Angle([1.0, 2.0] * u.arcsec),
        )


def test_interval_box_repr_str_pinned() -> None:
    """Interval and Box str/repr match their documented forms."""
    interval = Interval(start=3, stop=10)
    assert str(interval) == "3:10"
    assert repr(interval) == "Interval(start=3, stop=10)"

    box = Box.factory[0:5, 0:4]
    assert str(box) == f"[y={box.y}, x={box.x}]"
    assert repr(box) == f"Box(y={box.y!r}, x={box.x!r})"
    # repr round-trips through eval.
    assert eval(repr(box), {"Box": Box, "Interval": Interval}) == box


@skip_no_galsim
def test_yx_to_galsim_int_position() -> None:
    """Test YX.to_galsim_int_position converts to galsim.PositionI."""
    yx = YX(y=5, x=7)
    pos = yx.to_galsim_int_position()
    assert isinstance(pos, galsim.PositionI)
    assert pos.x == 7
    assert pos.y == 5


@skip_no_galsim
def test_yx_to_galsim_float_position() -> None:
    """Test YX.to_galsim_float_position converts to galsim.PositionD."""
    yx = YX(y=2.5, x=3.7)
    pos = yx.to_galsim_float_position()
    assert isinstance(pos, galsim.PositionD)
    assert pos.x == 3.7
    assert pos.y == 2.5


@skip_no_galsim
def test_xy_to_galsim_int_position() -> None:
    """Test XY.to_galsim_int_position converts to galsim.PositionI."""
    xy = XY(x=7, y=5)
    pos = xy.to_galsim_int_position()
    assert isinstance(pos, galsim.PositionI)
    assert pos.x == 7
    assert pos.y == 5


@skip_no_galsim
def test_xy_to_galsim_float_position() -> None:
    """Test XY.to_galsim_float_position converts to galsim.PositionD."""
    xy = XY(x=3.7, y=2.5)
    pos = xy.to_galsim_float_position()
    assert isinstance(pos, galsim.PositionD)
    assert pos.x == 3.7
    assert pos.y == 2.5


@skip_no_galsim
def test_box_to_galsim_bounds() -> None:
    """Test Box.to_galsim_bounds converts to galsim.BoundsI."""
    box = Box.factory[5:15, 10:30]
    bounds = box.to_galsim_bounds()
    assert isinstance(bounds, galsim.BoundsI)
    assert bounds.xmin == 10
    assert bounds.xmax == 29
    assert bounds.ymin == 5
    assert bounds.ymax == 14
