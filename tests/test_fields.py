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

import os
from typing import Any

import numpy as np
import pytest
from tadpl import Box, Image
from tadpl.fields import ChebyshevField, ProductField
from tadpl.tests import RoundtripFits, assert_images_equal, assert_values_equal

from lsst.images.fields import field_from_legacy, field_from_legacy_background
from lsst.images.tests import (
    compare_field_to_legacy,
    reset_afw_mask_planes,  # noqa: F401
)

try:
    from lsst.afw.image import MaskedImageF
    from lsst.afw.math import BackgroundList as LegacyBackgroundList
    from lsst.afw.math import BackgroundMI
    from lsst.afw.math import Chebyshev1Function2D as LegacyChebyshev1Function2D
    from lsst.afw.math import ChebyshevBoundedField as LegacyChebyshevBoundedField
    from lsst.afw.math import ProductBoundedField as LegacyProductBoundedField
    from lsst.geom import Box2D as LegacyBox2D

    HAVE_LEGACY = True
except ImportError:
    HAVE_LEGACY = False
    type LegacyBackgroundList = Any  # type: ignore[no-redef]
    type LegacyBox2D = Any  # type: ignore[no-redef]
    type LegacyChebyshev1Function2D = Any  # type: ignore[no-redef]
    type LegacyChebyshevBoundedField = Any  # type: ignore[no-redef]
    type LegacyProductBoundedField = Any  # type: ignore[no-redef]


EXTERNAL_DATA_DIR = os.environ.get("TESTDATA_IMAGES_DIR", None)
TEST_BOX = Box.factory[6:32, -7:26]


@pytest.fixture
def legacy_visit_background(reset_afw_mask_planes: None) -> LegacyBackgroundList:  # noqa: F811
    """Load and return an `lsst.afw.math.BackgroundList`.

    Skips if TESTDATA_IMAGES_DIR is unset or lsst.afw.math is unavailable.
    """
    if EXTERNAL_DATA_DIR is None:
        pytest.skip("TESTDATA_IMAGES_DIR is not in the environment.")
    filename = os.path.join(EXTERNAL_DATA_DIR, "dp2", "legacy", "visit_image_background.fits")
    return LegacyBackgroundList.readFits(filename)


def _make_legacy_chebyshev_field() -> LegacyChebyshevBoundedField:
    if not HAVE_LEGACY:
        pytest.skip("Legacy LSST packages could not be imported.")
    rng = np.random.default_rng(10)
    cheby_coeffs = rng.random((6, 3))
    return LegacyChebyshevBoundedField(TEST_BOX.to_legacy(), cheby_coeffs)


def _make_legacy_product_field() -> LegacyProductBoundedField:
    if not HAVE_LEGACY:
        pytest.skip("Legacy LSST packages could not be imported.")
    rng = np.random.default_rng(11)
    cheby2 = LegacyChebyshevBoundedField(TEST_BOX.to_legacy(), rng.standard_normal(size=(2, 2)))
    return LegacyProductBoundedField([_make_legacy_chebyshev_field(), cheby2])


def test_chebyshev_roundtrip() -> None:
    """Test converting ChebyshevField from and to legacy, and serializing it
    in between.
    """
    legacy_cheby = _make_legacy_chebyshev_field()
    cheby = field_from_legacy(legacy_cheby)
    assert isinstance(cheby, ChebyshevField)
    compare_field_to_legacy(cheby, legacy_cheby, subimage_bbox=Box.factory[8:12, -3:2])
    with RoundtripFits(cheby) as roundtrip:
        pass
    compare_field_to_legacy(roundtrip.result, legacy_cheby, subimage_bbox=Box.factory[8:12, -3:2])
    compare_field_to_legacy(roundtrip.result, cheby.to_legacy(), subimage_bbox=Box.factory[8:12, -3:2])


def test_product_roundtrip() -> None:
    """Test converting ProductField from and to legacy, and serializing it
    in between.
    """
    legacy_product = _make_legacy_product_field()
    product = field_from_legacy(legacy_product)
    assert isinstance(product, ProductField)
    compare_field_to_legacy(product, legacy_product, subimage_bbox=Box.factory[8:12, -3:2])
    with RoundtripFits(product) as roundtrip:
        pass
    compare_field_to_legacy(roundtrip.result, legacy_product, subimage_bbox=Box.factory[8:12, -3:2])
    compare_field_to_legacy(roundtrip.result, product.to_legacy(), subimage_bbox=Box.factory[8:12, -3:2])


def test_spline_simple() -> None:
    """Test SplineField against BackgroundMI with no missing data."""
    if not HAVE_LEGACY:
        pytest.skip("Legacy LSST packages could not be imported.")
    rng = np.random.default_rng(23)
    bins = MaskedImageF(Box.factory[0:5, 0:6].to_legacy())
    bins.image.array[:, :] = rng.standard_normal(bins.image.array.shape)
    bins.variance.array[::] = 1.0
    legacy_bg = BackgroundMI(TEST_BOX.to_legacy(), bins)
    spline = field_from_legacy_background(legacy_bg)
    render_bbox = TEST_BOX.padded(-3)
    assert_images_equal(
        spline.render(render_bbox),
        Image.from_legacy(
            legacy_bg.getImageF(render_bbox.to_legacy(), legacy_bg.getBackgroundControl().getInterpStyle())
        ),
        rtol=1e-7,
    )


def test_spline_one_nan() -> None:
    """Test SplineField against BackgroundMI with one missing data point."""
    if not HAVE_LEGACY:
        pytest.skip("Legacy LSST packages could not be imported.")
    rng = np.random.default_rng(24)
    bins = MaskedImageF(Box.factory[0:7, 0:6].to_legacy())
    bins.image.array[:, :] = rng.standard_normal(bins.image.array.shape)
    bins.image.array[3, 2] = np.nan
    bins.variance.array[::] = 1.0
    legacy_bg = BackgroundMI(TEST_BOX.to_legacy(), bins)
    spline = field_from_legacy_background(legacy_bg)
    render_bbox = TEST_BOX.padded(-3)
    assert_images_equal(
        spline.render(render_bbox),
        Image.from_legacy(
            legacy_bg.getImageF(
                render_bbox.to_legacy(),
                legacy_bg.getBackgroundControl().getInterpStyle(),
            )
        ),
        rtol=1e-7,
    )


def test_chebyshev1_function2() -> None:
    """Verify ChebyshevField.from_legacy_function2 and to_legacy_function2
    round-trip.
    """
    if not HAVE_LEGACY:
        pytest.skip("Legacy LSST packages could not be imported.")
    rng = np.random.default_rng(25)
    legacy_func2a = LegacyChebyshev1Function2D(4, LegacyBox2D(TEST_BOX.to_legacy()))
    legacy_func2a.setParameters(rng.standard_normal(legacy_func2a.getNParameters()))
    field = ChebyshevField.from_legacy_function2(legacy_func2a)
    legacy_func2b = field.to_legacy_function2()
    assert field.bounds == TEST_BOX
    xy_array = TEST_BOX.meshgrid(4)
    z_array = field(x=xy_array.x, y=xy_array.y)
    for z, x, y in zip(z_array.flat, xy_array.x.flat, xy_array.y.flat):
        assert_values_equal(legacy_func2a(x, y), z, rtol=1e-5)
        assert_values_equal(legacy_func2b(x, y), z, rtol=1e-5)


def test_visit_background(legacy_visit_background: LegacyBackgroundList) -> None:
    """Test field_from_legacy_background against a real visit image
    background.
    """
    bg_field = field_from_legacy_background(legacy_visit_background)
    assert_images_equal(bg_field.render(), Image.from_legacy(legacy_visit_background.getImage()), rtol=1e-6)
