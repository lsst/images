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
from tadpl import Box
from tadpl.psfs import BadKernelError, PointSpreadFunction
from tadpl.tests import RoundtripFits, RoundtripJson

from lsst.images.psfs import PSFExWrapper
from lsst.images.tests import (
    compare_psf_to_legacy,
    reset_afw_mask_planes,  # noqa: F401
)

try:
    from lsst.afw.detection import Psf as LegacyPsf
except ImportError:
    type LegacyPsf = Any  # type: ignore[no-redef]

EXTERNAL_DATA_DIR = os.environ.get("TESTDATA_IMAGES_DIR", None)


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


@pytest.mark.parametrize("compute", ["compute_kernel_image", "compute_stellar_image"])
@pytest.mark.parametrize("corruption", ["comp_nan", "comp_zero", "context_scale_zero", "comp_all_negative"])
def test_psfex_wrapper_rejects_unusable_total_flux(
    legacy_psfex_psf_and_bbox: tuple[LegacyPsf, Box],
    compute: str,
    corruption: str,
) -> None:
    """Test that a corrupted PSFEx model whose total flux is not a positive
    finite number raises BadKernelError, via the InvalidPsfError translation
    in LegacyPointSpreadFunction.
    """
    from lsst.afw.detection import InvalidPsfError
    from lsst.meas.extensions.psfex import PsfexPsf

    legacy_psf, bounds = legacy_psfex_psf_and_bbox
    data = legacy_psf.getSerializationData()
    if corruption == "comp_nan":
        data.comp[0] = np.nan
    elif corruption == "comp_zero":
        data.comp[:] = 0.0
    elif corruption == "context_scale_zero":
        data.context[0][1] = 0.0
    else:
        data.comp[:] = -np.abs(data.comp[:]) - 1e-6
    psf = PSFExWrapper(PsfexPsf.fromSerializationData(data), bounds)
    center = bounds.center
    with pytest.raises(BadKernelError) as excinfo:
        getattr(psf, compute)(x=center.x, y=center.y)
    assert isinstance(excinfo.value.__cause__, InvalidPsfError)
