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

"""Tests for reconstructing Image/MaskedImage from cut-down HDU lists such as
those written by ``dax_images_cutout``.
"""

from __future__ import annotations

from pathlib import Path

import astropy.io.fits
import astropy.units as u
import numpy as np
import pytest
from tadpl import Image, Mask, MaskedImage, MaskPlane
from tadpl import fits as images_fits
from tadpl.fits import FitsOpaqueMetadata

from lsst.images._legacy_methods._mask import mask_read_legacy_hdu


def make_legacy_masked_image_hdu_list(
    planes: dict[str, int],
    set_pixels: dict[str, tuple[int, int]],
    *,
    shape: tuple[int, int] = (6, 7),
    yx0: tuple[int, int] = (5, 8),
    rng: np.random.Generator | None = None,
) -> astropy.io.fits.HDUList:
    """Return an afw-style legacy cut-down HDUList with MP_ cards in the MASK
    HDU.
    """
    if rng is None:
        rng = np.random.default_rng(7)
    mask_data = np.zeros(shape, dtype=np.int32)
    for name, (y, x) in set_pixels.items():
        mask_data[y, x] |= 1 << planes[name]
    hdus: list[astropy.io.fits.hdu.base._BaseHDU] = [astropy.io.fits.PrimaryHDU()]
    for name, data in [
        ("IMAGE", rng.normal(0.0, 1.0, shape).astype("float32")),
        ("MASK", mask_data),
        ("VARIANCE", rng.normal(1.0, 0.1, shape).astype("float32")),
    ]:
        hdu = astropy.io.fits.ImageHDU(data=data, name=name)
        hdu.header["LTV1"] = -yx0[1]
        hdu.header["LTV2"] = -yx0[0]
        hdus.append(hdu)
    with images_fits.suppress_fits_card_warnings():
        for name, bit in planes.items():
            hdus[2].header[f"MP_{name}"] = bit
    return astropy.io.fits.HDUList(hdus)


def _schema_index(mask: Mask, name: str) -> int:
    """Return the zero-based plane index of the named plane in the mask
    schema.
    """
    return next(n for n, plane in enumerate(mask.schema) if plane is not None and plane.name == name)


AFW_VISIT_BITS = {
    "BAD": 0,
    "SAT": 1,
    "INTRP": 2,
    "CR": 3,
    "EDGE": 4,
    "DETECTED": 5,
    "DETECTED_NEGATIVE": 6,
    "SUSPECT": 7,
    "NO_DATA": 8,
}


def _legacy_mask_hdu(
    set_pixels: dict[str, tuple[int, int]], *, shape: tuple[int, int] = (6, 7)
) -> astropy.io.fits.ImageHDU:
    """Return a standalone afw-style MASK ImageHDU with MP_ cards."""
    data = np.zeros(shape, dtype=np.int32)
    for name, (y, x) in set_pixels.items():
        data[y, x] |= 1 << AFW_VISIT_BITS[name]
    hdu = astropy.io.fits.ImageHDU(data=data, name="MASK")
    hdu.header["LTV1"] = -8
    hdu.header["LTV2"] = -5
    with images_fits.suppress_fits_card_warnings():
        for name, bit in AFW_VISIT_BITS.items():
            hdu.header[f"MP_{name}"] = bit
    return hdu


def _legacy_full_hdu_list(
    set_pixels: dict[str, tuple[int, int]], *, shape: tuple[int, int] = (6, 7)
) -> astropy.io.fits.HDUList:
    """Return an afw-style full HDUList (PRIMARY+IMAGE+MASK+VARIANCE) with MP_
    cards.
    """
    hdus: list[astropy.io.fits.hdu.base._BaseHDU] = [astropy.io.fits.PrimaryHDU()]
    for name, data in [
        ("IMAGE", np.zeros(shape, dtype=np.float32)),
        ("MASK", None),
        ("VARIANCE", np.ones(shape, dtype=np.float32)),
    ]:
        if name == "MASK":
            hdus.append(_legacy_mask_hdu(set_pixels, shape=shape))
        else:
            hdu = astropy.io.fits.ImageHDU(data=data, name=name)
            hdu.header["LTV1"] = -8
            hdu.header["LTV2"] = -5
            hdus.append(hdu)
    return astropy.io.fits.HDUList(hdus)


def test_legacy_non_cell_coadd_from_hdu_list() -> None:
    """Verify a legacy afw-style cut-down HDUList reconstructs a MaskedImage
    with MP_ planes.
    """
    planes = {"BAD": 0, "DETECTED": 5, "INEXACT_PSF": 11, "SENSOR_EDGE": 14}
    set_pixels = {"DETECTED": (1, 2), "INEXACT_PSF": (3, 4), "SENSOR_EDGE": (5, 6)}
    hdul = make_legacy_masked_image_hdu_list(planes, set_pixels)
    result = MaskedImage.from_legacy_hdu_list(hdul)
    assert "SENSOR_EDGE" in result.mask.schema.names
    assert result.mask.get("SENSOR_EDGE")[5, 6]
    assert result.mask.get("INEXACT_PSF")[3, 4]
    assert result.mask.bbox.y.start == 5
    assert result.mask.bbox.x.start == 8


@pytest.mark.parametrize(
    ("bunit", "instrumental_unit", "expected"),
    [("adu", "electron", u.electron), ("ADU", None, u.adu), ("nJy", None, u.nJy)],
)
def test_legacy_image_from_hdu_list(bunit: str, instrumental_unit: str | None, expected: u.UnitBase) -> None:
    """Verify a legacy afw-style cut-down HDUList reconstructs an Image with
    the units afw meant and the origin its LTV cards give.
    """
    primary = astropy.io.fits.PrimaryHDU()
    if instrumental_unit is not None:
        primary.header["HIERARCH LSST ISR UNITS"] = instrumental_unit
    hdu = astropy.io.fits.ImageHDU(data=np.ones((4, 5), dtype=np.float32), name="IMAGE")
    hdu.header["BUNIT"] = bunit
    hdu.header["LTV1"] = -8
    hdu.header["LTV2"] = -5
    result = Image.from_legacy_hdu_list(astropy.io.fits.HDUList([primary, hdu]))
    assert result.unit == expected
    assert result.bbox.y.start == 5
    assert result.bbox.x.start == 8
    assert result.array.shape == (4, 5)


def test_legacy_mp_ltv_path() -> None:
    """Verify the legacy MP_/LTV branch reads a synthetic afw-style MASK HDU
    correctly.
    """
    data = np.zeros((6, 7), dtype=np.int32)
    data[1, 2] = 0b01  # BAD
    data[3, 4] = 0b10  # SAT
    hdu = astropy.io.fits.ImageHDU(data=data, name="MASK")
    hdu.header["LTV1"] = -8
    hdu.header["LTV2"] = -5
    hdu.header["MP_BAD"] = 0
    hdu.header["MP_SAT"] = 1
    plane_map = {"BAD": MaskPlane("BAD", "bad"), "SAT": MaskPlane("SATURATED", "saturated")}
    mask = mask_read_legacy_hdu(hdu, FitsOpaqueMetadata(), plane_map=plane_map)
    assert mask.bbox.y.start == 5
    assert mask.bbox.x.start == 8
    assert set(mask.schema.names) == {"BAD", "SATURATED"}
    assert mask.get("BAD")[1, 2]
    assert mask.get("SATURATED")[3, 4]
    assert not mask.get("BAD")[3, 4]


def test_read_legacy_strip_false_keeps_cards() -> None:
    """Verify MaskPlane.read_legacy with strip=False reads planes but leaves
    MP_ cards in the header.
    """
    header = astropy.io.fits.Header()
    header["MP_BAD"] = 0
    header["MP_SAT"] = 1
    planes = MaskPlane.read_legacy(header, strip=False)
    assert planes == {"BAD": 0, "SAT": 1}
    assert "MP_BAD" in header
    assert "MP_SAT" in header


def test_read_legacy_default_strips_cards() -> None:
    """Verify MaskPlane.read_legacy default strips MP_ cards from the
    header.
    """
    header = astropy.io.fits.Header()
    header["MP_BAD"] = 0
    header["MP_SAT"] = 1
    planes = MaskPlane.read_legacy(header)
    assert planes == {"BAD": 0, "SAT": 1}
    assert "MP_BAD" not in header
    assert "MP_SAT" not in header


def test_read_legacy_hdu_reindexes_retained_cards() -> None:
    """Verify mask_read_legacy_hdu with strip_legacy_planes=False rewrites MP_
    cards to new bit positions.
    """
    hdu = _legacy_mask_hdu({"SUSPECT": (1, 2), "NO_DATA": (3, 4), "BAD": (0, 0)})
    mask = mask_read_legacy_hdu(hdu, FitsOpaqueMetadata(), strip_legacy_planes=False)
    assert mask.get("SUSPECT")[1, 2]
    assert mask.get("NO_DATA")[3, 4]
    assert _schema_index(mask, "SUSPECT") == 6
    assert _schema_index(mask, "NO_DATA") == 7
    assert hdu.header["MP_SUSPECT"] == 6
    assert hdu.header["MP_NO_DATA"] == 7
    assert hdu.header["MP_BAD"] == 0
    assert hdu.header["MP_DETECTED"] == 5
    assert "MP_DETECTED_NEGATIVE" not in hdu.header


def test_read_legacy_hdu_default_strips() -> None:
    """Verify mask_read_legacy_hdu default behavior strips all MP_ cards."""
    hdu = _legacy_mask_hdu({"BAD": (0, 0)})
    mask_read_legacy_hdu(hdu, FitsOpaqueMetadata())
    assert not [k for k in hdu.header if k.startswith("MP_")]


def test_from_hdu_list_round_trips_reindexed_mp_cards(tmp_path: Path) -> None:
    """Verify a reconstructed legacy MaskedImage re-serializes with correct MP_
    bit indices.
    """
    hdul = _legacy_full_hdu_list({"SUSPECT": (1, 2), "NO_DATA": (3, 4), "BAD": (0, 0)})
    masked_image = MaskedImage.from_legacy_hdu_list(hdul)
    path = str(tmp_path / "out.fits")
    masked_image.write(path)
    with astropy.io.fits.open(path) as out:
        header = out["MASK"].header
        array = np.asarray(out["MASK"].data)
    mskn = {header[k]: int(k.removeprefix("MSKN")) for k in header if k.startswith("MSKN")}
    assert header["MP_SUSPECT"] == mskn["SUSPECT"]
    assert header["MP_NO_DATA"] == mskn["NO_DATA"]
    assert header["MP_SUSPECT"] == 6
    assert "MP_DETECTED_NEGATIVE" not in header
    assert array[1, 2] & (1 << header["MP_SUSPECT"])
    assert array[3, 4] & (1 << header["MP_NO_DATA"])
    assert array[0, 0] & (1 << header["MP_BAD"])


def test_normal_read_strips_mp_cards(tmp_path: Path) -> None:
    """Verify a normal read + rewrite of a legacy-cutout file drops the MP_
    cards.
    """
    hdul = _legacy_full_hdu_list({"SUSPECT": (1, 2), "NO_DATA": (3, 4), "BAD": (0, 0)})
    masked_image = MaskedImage.from_legacy_hdu_list(hdul)
    legacy_cutout = str(tmp_path / "legacy_cutout.fits")
    masked_image.write(legacy_cutout)
    with astropy.io.fits.open(legacy_cutout) as out:
        assert [k for k in out["MASK"].header if k.startswith("MP_")]
    rewritten = str(tmp_path / "rewritten.fits")
    MaskedImage.read(legacy_cutout).write(rewritten)
    with astropy.io.fits.open(rewritten) as out:
        assert not [k for k in out["MASK"].header if k.startswith("MP_")]
