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

__all__ = (
    "FITS_SOURCE_REGEX",
    "JSON_COLUMN",
    "JSON_EXTNAME",
    "ExtensionHDU",
    "ExtensionKey",
    "FitsCompressionAlgorithm",
    "FitsCompressionOptions",
    "FitsDitherAlgorithm",
    "FitsExternalMetadata",
    "FitsOpaqueMetadata",
    "FitsQuantizationOptions",
    "InvalidFitsArchiveError",
    "PointerModel",
    "PrecompressedImage",
    "add_offset_wcs",
    "parse_legacy_bunit",
    "read_offset_wcs",
    "read_yx0",
    "strip_butler_cards",
    "strip_legacy_exposure_cards",
    "strip_wcs_cards",
    "suppress_fits_card_warnings",
)

import contextlib

import dataclasses

import enum

import itertools

import re

import string

import warnings

from collections.abc import Iterator

from typing import Any, ClassVar, Self, final

import astropy.io.fits

import astropy.io.fits.verify

import numpy as np

import pydantic

from .._geom import YX, Box

from ..serialization import (
    ArchiveReadError,
    ExternalMetadata,
    ExternalMetadataValue,
    OpaqueArchiveMetadata,
    TableColumnModel,
)

@final
@dataclasses.dataclass
class FitsOpaqueMetadata(OpaqueArchiveMetadata):

    def extract_legacy_primary_header(self, header: astropy.io.fits.Header) -> dict[str, Any]:
        """Update the opaque metadata with the header of the primary HDU
        of a legacy (`lsst.afw.image`) FITS file, stripping cards we know we
        don't need and extracting any ``LSST IMAGES ...`` cards into a
        dictionary we return.

        Parameters
        ----------
        header
            Primary HDU header of the legacy FITS file.
        """
        metadata: dict[str, Any] = {}
        for n in itertools.count():
            if (key := header.pop(f"LSST IMAGES KEY {n + 1}", ...)) is ...:
                break
            value = header.pop(f"LSST IMAGES VALUE {n + 1}")
            metadata[key] = value
        primary_header = header.copy(strip=True)
        # No idea what these spare TAN-SIP headers are doing in the afw
        # FITS files, but we'll strip them here:
        primary_header.remove("A_ORDER", ignore_missing=True)
        primary_header.remove("B_ORDER", ignore_missing=True)
        primary_header.remove("DATE", ignore_missing=True)
        strip_legacy_exposure_cards(primary_header)
        strip_butler_cards(primary_header)
        self.headers[ExtensionKey()] = primary_header
        return metadata

    def get_instrumental_unit(self) -> astropy.units.UnitBase | None:
        """Extract the ``LSST ISR UNIT`` key from the primary header (if it
        exists) and wrap it with Astropy.
        """
        if (primary_header := self.headers.get(ExtensionKey())) is not None:
            if (instrumental_unit_str := primary_header.get("LSST ISR UNITS")) is not None:
                return astropy.units.Unit(instrumental_unit_str)
        return None

def strip_legacy_exposure_cards(header: astropy.io.fits.Header) -> None:
    """Strip header keywords added by lsst.afw.image.Exposure.

    Parameters
    ----------
    header
        FITS header to strip exposure cards from in place.
    """
    header.remove("AR_HDU", ignore_missing=True)
    for name in (
        "FILTER",
        "DETECTOR",
        "VALID_POLYGON",
        "SKYWCS",
        "PSF",
        "SUMMARYSTATS",
        "AP_CORR_MAP",
        "PHOTOCALIB",
    ):
        header.remove(f"{name}_ID", ignore_missing=True)
        header.remove(f"ARCHIVE_ID_{name}", ignore_missing=True)

def parse_legacy_bunit(
    bunit: str, instrumental_unit: astropy.units.UnitBase | None = None
) -> astropy.units.UnitBase:
    """Handle a BUNIT value written by lsst.afw or LSST-supported instruments.

    Parameters
    ----------
    bunit
        BUNIT FITS header card value.
    instrumental_unit
        The correct instrumental unit for this instrument's post-ISR images.
        Should only be passed if this *is* a post-ISR image.

    Notes
    -----
    This works around two problems with the FITS BUNIT headers:

    - At least according to Astropy, BUNIT='ADU' is not valid but 'adu' is.
    - Some files are written with BUNIT='adu' when the LSSTCam ISR's output
      units are 'electron'.
    """
    bunit = bunit.replace("ADU", "adu")
    try:
        unit = astropy.units.Unit(bunit, format="fits")
    except ValueError:
        # Accept non-FITS units by assuming Astropy can still figure
        # them out if we don't specify the format.
        unit = astropy.units.Unit(bunit)
    # Fix incorrect BUNIT='adu' in LSST preliminary_visit_image, accounting
    # for variance planes with squared units as well.
    if unit == astropy.units.adu and instrumental_unit == astropy.units.electron:
        unit = astropy.units.electron
    if unit == astropy.units.adu**2 and instrumental_unit == astropy.units.electron:
        unit = astropy.units.electron**2
    return unit
