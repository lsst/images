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
from pathlib import Path
from typing import Any

import astropy.io.fits
import astropy.units as u
import numpy as np
import pytest
from tadpl import GeneralFrame, Image, MaskedImage, MaskPlane, MaskSchema, SkyProjection
from tadpl.fits import FitsOpaqueMetadata
from tadpl.tests import RoundtripFits

from lsst.images import get_legacy_visit_image_mask_planes
from lsst.images._legacy_methods._masked_image import fill_legacy_metadata
from lsst.images.tests import (
    compare_masked_image_to_legacy,
    reset_afw_mask_planes,  # noqa: F401
)

try:
    from lsst.afw.image import MaskedImageReader as LegacyMaskedImageReader

except ImportError:
    type LegacyMaskedImageReader = Any  # type: ignore[no-redef]

EXTERNAL_DATA_DIR = os.environ.get("TESTDATA_IMAGES_DIR", None)


@dataclasses.dataclass
class _LegacyTestData:
    masked_image: MaskedImage
    reader: LegacyMaskedImageReader
    plane_map: dict[str, MaskPlane]


@pytest.fixture
def legacy_test_data(reset_afw_mask_planes: None) -> _LegacyTestData:  # noqa: F811
    """Return a Mask read directly from the legacy test dataset and a legacy
    reader for that image.

    Skips if TESTDATA_IMAGES_DIR is unset or lsst.afw.image is unavailable.
    """
    # reset_afw_mask_planes will have already skipped if afw is not available.
    from lsst.afw.image import MaskedImageFitsReader

    if EXTERNAL_DATA_DIR is None:
        pytest.skip("TESTDATA_IMAGES_DIR is not in the environment.")
    filename = os.path.join(EXTERNAL_DATA_DIR, "dp2", "legacy", "visit_image.fits")
    plane_map = get_legacy_visit_image_mask_planes()
    masked_image = MaskedImage.read_legacy(filename, plane_map=plane_map)
    reader = MaskedImageFitsReader(filename)
    return _LegacyTestData(masked_image=masked_image, reader=reader, plane_map=plane_map)


def _make_wcs() -> astropy.wcs.WCS:
    """Build a gnomonic FITS WCS with 0.1 arcsec pixels at (12, 13) deg.

    The reference pixel is at 0-based pixel (x=5, y=6).
    """
    wcs = astropy.wcs.WCS(naxis=2)
    # FITS CRPIX is 1-based, so CRPIX (6, 7) is 0-based pixel (x=5, y=6).
    wcs.wcs.crpix = [6.0, 7.0]
    wcs.wcs.crval = [12.0, 13.0]
    scale = 0.1 / 3600.0
    wcs.wcs.cd = [[-scale, 0.0], [0.0, scale]]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def make_masked_image() -> MaskedImage:
    """Return a freshly-constructed MaskedImage with BAD and HUNGRY mask
    planes set.
    """
    rng = np.random.default_rng(500)
    masked_image = MaskedImage(
        Image(rng.normal(100.0, 8.0, size=(200, 251)), dtype=np.float64, unit=u.nJy, yx0=(5, 8)),
        mask_schema=MaskSchema(
            [
                MaskPlane("BAD", "Pixel is very bad, possibly downright evil."),
                MaskPlane("HUNGRY", "Pixel hasn't had enough to eat today."),
            ]
        ),
        metadata={"fifty": "5 * 10"},
        sky_projection=SkyProjection.from_fits_wcs(_make_wcs(), GeneralFrame(unit=u.pix)),
    )
    masked_image.mask.array |= np.multiply.outer(
        masked_image.image.array < 102.0,
        masked_image.mask.schema.bitmask("BAD"),
    )
    masked_image.mask.array |= np.multiply.outer(
        masked_image.image.array > 98.0,
        masked_image.mask.schema.bitmask("HUNGRY"),
    )
    masked_image.variance.array = rng.normal(64.0, 0.5, size=masked_image.bbox.shape)
    return masked_image


def test_fits_roundtrip_legacy_read(reset_afw_mask_planes: None) -> None:  # noqa: F811
    """Verify a round-tripped MaskedImageV2 can be read back as a legacy afw
    MaskedImage.
    """
    try:
        import lsst.afw.image
    except ImportError:
        pytest.skip("afw could not be imported")
    mi = make_masked_image()
    with RoundtripFits(mi, "MaskedImageV2") as roundtrip:
        legacy_masked_image = roundtrip.get(storageClass="MaskedImage")
        assert isinstance(legacy_masked_image, lsst.afw.image.MaskedImage)
        compare_masked_image_to_legacy(mi, legacy_masked_image, expect_view=False)


def test_legacy_uncompressed_read_is_native_byte_order(
    tmp_path: Path,
    reset_afw_mask_planes: None,  # noqa: F811
) -> None:
    """Verify that reading an uncompressed legacy FITS file yields arrays
    in native byte order that can be converted back to afw.
    """
    mi = MaskedImage(
        Image(np.arange(20, dtype=np.float32).reshape(4, 5)),
        mask_schema=MaskSchema([MaskPlane("BAD", "Pixel is bad.")]),
    )
    path = tmp_path / "legacy_uncompressed.fits"
    mi.to_legacy().writeFits(str(path))
    with astropy.io.fits.open(path) as hdu_list:
        assert not hdu_list[1].data.dtype.isnative
    masked_result = MaskedImage.read_legacy(path)
    image_result = Image.read_legacy(path)
    for image in (masked_result.image, masked_result.variance, image_result):
        assert image.array.dtype.isnative
    np.testing.assert_array_equal(masked_result.image.array, mi.image.array)
    np.testing.assert_array_equal(image_result.array, mi.image.array)
    masked_result.to_legacy()
    image_result.to_legacy()


def test_legacy(legacy_test_data: _LegacyTestData) -> None:
    """Test MaskedImage.read_legacy, MaskedImage.to_legacy, and
    MaskedImage.from_legacy.
    """
    legacy_masked_image = legacy_test_data.reader.read()
    compare_masked_image_to_legacy(
        legacy_test_data.masked_image,
        legacy_masked_image,
        plane_map=legacy_test_data.plane_map,
        expect_view=False,
    )
    compare_masked_image_to_legacy(
        legacy_test_data.masked_image,
        legacy_test_data.masked_image.to_legacy(plane_map=legacy_test_data.plane_map),
        plane_map=legacy_test_data.plane_map,
        expect_view=True,
    )
    compare_masked_image_to_legacy(
        MaskedImage.from_legacy(legacy_masked_image, plane_map=legacy_test_data.plane_map),
        legacy_masked_image,
        expect_view=True,
        plane_map=legacy_test_data.plane_map,
    )


def test_repeated_legacy_metadata_keys(reset_afw_mask_planes: None) -> None:  # noqa: F811
    """Test that a key present on more than one FITS card keeps all of its
    values in the legacy metadata.
    """
    from lsst.daf.base import PropertyList

    opaque_metadata = FitsOpaqueMetadata()
    header = astropy.io.fits.Header()
    # SubtractBackgroundTask writes one BGMEAN card per background fit.
    header.append(("BGMEAN", 1.5), end=True)
    header.append(("BGMEAN", 2.5), end=True)
    header.append(("PLATFORM", "lsstcam"), end=True)
    opaque_metadata.extract_legacy_primary_header(header)
    masked_image = make_masked_image()
    masked_image._opaque_metadata = opaque_metadata
    legacy_metadata = PropertyList()
    fill_legacy_metadata(masked_image, legacy_metadata)
    assert legacy_metadata.getArray("BGMEAN") == [1.5, 2.5]
    assert legacy_metadata["PLATFORM"] == "lsstcam"


"""A tile shape with enough pixels for every plane to be read in a thread."""

"""A tile shape with enough pixels for whole planes to be read in two
threads, but too few for a thread each or for subimages to use threads.
"""
