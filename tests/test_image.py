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

import dataclasses
import os
from typing import TYPE_CHECKING, Any

import pytest
from tadpl import Box, DetectorFrame, Image
from tadpl.tests import RoundtripFits, assert_images_equal

import lsst.utils.tests
from lsst.images.tests import (
    compare_image_to_legacy,
    reset_afw_mask_planes,  # noqa: F401
)

if TYPE_CHECKING:
    try:
        from lsst.afw.image import MaskedImageReader as LegacyMaskedImageReader
    except ImportError:
        type LegacyMaskedImageReader = Any  # type: ignore[no-redef]

EXTERNAL_DATA_DIR = os.environ.get("TESTDATA_IMAGES_DIR", None)


@dataclasses.dataclass
class _LegacyTestData:
    image: Image
    reader: LegacyMaskedImageReader


@pytest.fixture
def legacy_test_data(reset_afw_mask_planes: None) -> _LegacyTestData:  # noqa: F811
    """Return an Image read directly from the legacy test dataset and a legacy
    reader for that image.

    Skips if TESTDATA_IMAGES_DIR is unset or lsst.afw.image is unavailable.
    """
    # reset_afw_mask_planes will have already skipped if afw is not available.
    from lsst.afw.image import MaskedImageFitsReader

    if EXTERNAL_DATA_DIR is None:
        pytest.skip("TESTDATA_IMAGES_DIR is not in the environment.")
    filename = os.path.join(EXTERNAL_DATA_DIR, "dp2", "legacy", "visit_image.fits")
    det_frame = DetectorFrame(instrument="Inst", visit=1234, detector=1, bbox=Box.factory[1:4096, 1:4096])
    image = Image.read_legacy(filename, preserve_quantization=True, fits_wcs_frame=det_frame)
    reader = MaskedImageFitsReader(filename)
    return _LegacyTestData(image, reader)


def test_legacy(legacy_test_data: _LegacyTestData) -> None:
    """Test Image.read_legacy, Image.to_legacy, and Image.from_legacy."""
    legacy_image = legacy_test_data.reader.readImage()
    compare_image_to_legacy(legacy_test_data.image, legacy_image, expect_view=False)
    # Converting back to afw will not share memory, because
    # preserve_quantization=True makes the array read-only and to_legacy
    # has to copy in that case.
    compare_image_to_legacy(legacy_test_data.image, legacy_test_data.image.to_legacy(), expect_view=False)
    # Converting from afw will always share memory.
    image_view = Image.from_legacy(legacy_image)
    compare_image_to_legacy(image_view, legacy_image, expect_view=True)
    # Converting back to afw from the in-memory view will be another view.
    compare_image_to_legacy(image_view, image_view.to_legacy(), expect_view=True)
    # Write the image out in the new format, and test that we can read it
    # back either way.
    with RoundtripFits(legacy_test_data.image, storage_class="ImageV2") as roundtrip:
        pass
    assert_images_equal(roundtrip.result, legacy_test_data.image, expect_view=False)


def test_legacy_butler_read(legacy_test_data: _LegacyTestData) -> None:
    """Test that a round-tripped ImageV2 can be read back as a legacy afw
    Image via Butler.
    """
    with RoundtripFits(legacy_test_data.image, storage_class="ImageV2") as roundtrip:
        legacy_image = roundtrip.get(storageClass="Image")
        assert isinstance(legacy_image, lsst.afw.image.Image)
        compare_image_to_legacy(legacy_test_data.image, legacy_image, expect_view=False)
