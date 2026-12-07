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
from tadpl.psfs import GaussianPointSpreadFunction, PiffWrapper, PointSpreadFunction
from tadpl.tests import RoundtripFits, RoundtripJson, RoundtripNdf

from lsst.images.psfs import PSFExWrapper
from lsst.images.tests import (
    compare_psf_to_legacy,
    reset_afw_mask_planes,  # noqa: F401
)

try:
    import h5py  # noqa: F401

    HAVE_H5PY = True
except ImportError:
    HAVE_H5PY = False

try:
    from lsst.afw.detection import Psf as LegacyPsf
except ImportError:
    type LegacyPsf = Any  # type: ignore[no-redef]

EXTERNAL_DATA_DIR = os.environ.get("TESTDATA_IMAGES_DIR", None)

skip_no_h5py = pytest.mark.skipif(not HAVE_H5PY, reason="h5py is not installed")


@pytest.fixture
def legacy_piff_psf_and_bbox(reset_afw_mask_planes: None) -> tuple[LegacyPsf, Box]:  # noqa: F811
    """Return a legacy-wrapped Piff PSF and its bounding box.

    Skips if TESTDATA_IMAGES_DIR is unset, piff is unavailable, or afw is
    unavailable.
    """
    # reset_afw_mask_planes will have already skipped if afw is not available.
    from lsst.afw.image import ExposureFitsReader

    if EXTERNAL_DATA_DIR is None:
        pytest.skip("TESTDATA_IMAGES_DIR is not in the environment.")
    try:
        import piff  # noqa: F401
    except ImportError:
        pytest.skip("'piff' could not be imported.")
    filename = os.path.join(EXTERNAL_DATA_DIR, "dp2", "legacy", "visit_image.fits")
    reader = ExposureFitsReader(filename)
    legacy_psf = reader.readPsf()
    bounds = Box.from_legacy(reader.readBBox())
    return legacy_psf, bounds


@pytest.fixture
def legacy_psfex_psf_and_bbox(reset_afw_mask_planes: None) -> tuple[LegacyPsf, Box]:  # noqa: F811
    """Return a legacy PSFEx PSF and its bounding box

    Skips if TESTDATA_IMAGES_DIR is unset, afw is unavailable, or psfex is
    unavailable.
    """
    if EXTERNAL_DATA_DIR is None:
        pytest.skip("TESTDATA_IMAGES_DIR is not in the environment.")
    try:
        from lsst.afw.image import ExposureFitsReader
        from lsst.meas.extensions.psfex import PsfexPsf  # noqa: F401
    except ImportError:
        pytest.skip("'lsst.afw.image' or 'lsst.meas.extensions.psfex' could not be imported.")
    filename = os.path.join(EXTERNAL_DATA_DIR, "dp2", "legacy", "preliminary_visit_image.fits")
    reader = ExposureFitsReader(filename)
    legacy_psf = reader.readPsf()
    bounds = Box.from_legacy(reader.readBBox())
    return legacy_psf, bounds


def test_gaussian_from_legacy(reset_afw_mask_planes: None) -> None:  # noqa: F811
    """Test converting a legacy GaussianPsf to and from
    GaussianPointSpreadFunction.
    """
    # reset_afw_mask_planes will have already skipped if afw is not available.
    from lsst.afw.detection import GaussianPsf
    from lsst.geom import Point2D

    bounds = Box.factory[0:64, 0:48]
    legacy_psf = GaussianPsf(33, 33, 2.5)
    psf = PointSpreadFunction.from_legacy(legacy_psf, bounds)
    assert isinstance(psf, GaussianPointSpreadFunction)
    assert psf == GaussianPointSpreadFunction(2.5, bounds=bounds, stamp_size=33)
    # The kernels match to round-off, so compare_psf_to_legacy (which checks
    # exact equality) cannot be used.
    for x, y in [(10.0, 10.0), (10.3, 20.7)]:
        legacy_kernel = Image.from_legacy(legacy_psf.computeKernelImage(Point2D(x, y)))
        kernel = psf.compute_kernel_image(x=x, y=y)
        assert kernel.bbox == legacy_kernel.bbox
        np.testing.assert_allclose(kernel.array, legacy_kernel.array, rtol=0, atol=1e-15)
    legacy_psf_2 = psf.to_legacy()
    assert isinstance(legacy_psf_2, GaussianPsf)
    assert legacy_psf_2.getSigma() == legacy_psf.getSigma()
    assert legacy_psf_2.getDimensions() == legacy_psf.getDimensions()

    with pytest.raises(ValueError, match="must be square"):
        PointSpreadFunction.from_legacy(GaussianPsf(33, 31, 2.5), bounds)


def test_piff(legacy_piff_psf_and_bbox: tuple[LegacyPsf, Box]) -> None:
    """Test round-tripping a legacy Piff PSF through FITS and JSON archives,
    and converting it back to a legacy PSF.
    """
    from piff import PSF

    legacy_psf, bounds = legacy_piff_psf_and_bbox
    psf = PointSpreadFunction.from_legacy(legacy_psf, bounds)
    assert isinstance(psf, PiffWrapper)
    assert psf.bounds == bounds
    assert isinstance(psf.piff_psf, PSF)
    compare_psf_to_legacy(psf, legacy_psf)
    with RoundtripFits(psf) as roundtrip1:
        pass
    compare_psf_to_legacy(roundtrip1.result, legacy_psf)
    with RoundtripJson(psf) as roundtrip2:
        pass
    compare_psf_to_legacy(roundtrip2.result, legacy_psf)
    legacy_psf_2 = roundtrip1.result.to_legacy()
    compare_psf_to_legacy(psf, legacy_psf_2)
    assert legacy_psf.getAveragePosition() == legacy_psf_2.getAveragePosition()


@skip_no_h5py
def test_piff_ndf_roundtrip(legacy_piff_psf_and_bbox: tuple[LegacyPsf, Box]) -> None:
    """Test round-tripping a legacy Piff PSF through an NDF archive."""
    legacy_psf, bounds = legacy_piff_psf_and_bbox
    psf = PointSpreadFunction.from_legacy(legacy_psf, bounds)
    with RoundtripNdf(psf) as roundtrip:
        pass
    compare_psf_to_legacy(roundtrip.result, legacy_psf)


def test_psfex(legacy_psfex_psf_and_bbox: tuple[LegacyPsf, Box]) -> None:
    """Test wrapping a legacy PSFEx PSF and round-tripping through FITS and
    JSON.
    """
    from lsst.meas.extensions.psfex import PsfexPsf

    legacy_psf, bounds = legacy_psfex_psf_and_bbox
    psf = PointSpreadFunction.from_legacy(legacy_psf, bounds)
    assert isinstance(psf, PSFExWrapper)
    assert psf.bounds == bounds
    assert isinstance(psf.legacy_psf, PsfexPsf)
    compare_psf_to_legacy(psf, legacy_psf)
    with RoundtripFits(psf) as roundtrip1:
        pass
    compare_psf_to_legacy(roundtrip1.result, legacy_psf)
    with RoundtripJson(psf) as roundtrip2:
        pass
    compare_psf_to_legacy(roundtrip2.result, legacy_psf)
