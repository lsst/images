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
    "image_from_legacy",
    "image_from_legacy_hdu_list",
    "image_read_legacy",
    "image_read_legacy_hdu",
    "image_to_legacy",
)

from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

import astropy.io.fits
import astropy.units
import astropy.wcs
from tadpl import YX, Frame, GeneralFrame, Image, SkyProjection, fits

from lsst.resources import ResourcePath, ResourcePathExpression

from .fits._common import extract_legacy_primary_header, get_instrumental_unit, parse_legacy_bunit

if TYPE_CHECKING:
    try:
        from lsst.afw.image import Image as LegacyImage
    except ImportError:
        type LegacyImage = Any  # type: ignore[no-redef]

DEFAULT_PIXEL_FRAME = GeneralFrame(unit=astropy.units.pix)
"""Frame given to a projection read from a FITS WCS when none is named."""


def image_from_legacy(
    legacy: LegacyImage,
    unit: astropy.units.UnitBase | None = None,
    *,
    sky_projection: SkyProjection[Any] | None = None,
) -> Image:
    """Convert from an `lsst.afw.image.Image` instance.

    Parameters
    ----------
    legacy
        An `lsst.afw.image.Image` instance that will share pixel data with
       the returned object.
    unit
        Units of the image.
    sky_projection
        Projection from pixels to xky.
    """
    return Image(
        legacy.array, yx0=YX(y=legacy.getY0(), x=legacy.getX0()), unit=unit, sky_projection=sky_projection
    )


def image_to_legacy(self: Image, *, copy: bool | None = None) -> LegacyImage:  # numpydoc ignore=PR01
    """Convert to an `lsst.afw.image.Image` instance.

    Parameters
    ----------
    copy
        If `True`, always copy the pixel data.  If `False`, return a view,
        and raise `TypeError` if the pixel data is read-only (this is not
        supported by afw).  If `None`, only copy if the pixel data is
        read-only.
    """
    import lsst.afw.image
    import lsst.geom

    array = self._array
    if copy:
        array = array.copy()
    elif not self._array.flags.writeable:
        if copy is None:
            array = array.copy()
        else:
            raise TypeError("Cannot create a legacy lsst.afw.image.Image view into a read-only array.")

    return lsst.afw.image.Image(
        array,
        deep=False,
        dtype=array.dtype.type,
        xy0=lsst.geom.Point2I(self._bbox.x.min, self._bbox.y.min),
    )


def image_from_legacy_hdu_list(
    hdu_list: astropy.io.fits.HDUList,
    *,
    fits_wcs_frame: Frame | None = DEFAULT_PIXEL_FRAME,
) -> Image:
    """Reconstruct an `~lsst.images.Image` from a cut-down HDU list whose
    image HDU may have been written by `lsst.afw.image`.

    This reads only the first two HDUs (the primary HDU and the image
    HDU), as written for the image-only cut-outs produced by
    ``dax_images_cutout``: a file with its JSON-tree, index, and any
    nested-archive HDUs dropped.  The image units are interpreted the way
    `read_legacy` interprets them.

    Parameters
    ----------
    hdu_list
        HDU list whose first HDU is the primary header and whose second
        HDU holds the image pixels.
    fits_wcs_frame
        Pixel-grid `~lsst.images.Frame` for the
        `~lsst.images.SkyProjection` reconstructed from the image HDU's
        FITS WCS.  Defaults to a plain pixel frame; pass `None` to skip
        attaching a projection.

    Returns
    -------
    `~lsst.images.Image`
        The reconstructed image, ready to be re-serialized as a normal
        ``lsst.images`` file.

    Notes
    -----
    The headers of the consumed HDUs are modified in place (WCS and other
    interpreted cards are stripped), as in `read_legacy`.
    """
    opaque_metadata = fits.FitsOpaqueMetadata()
    opaque_metadata.add_cutdown_primary_header(hdu_list[0].header)
    result = image_read_legacy_hdu(
        hdu_list[1], opaque_metadata, preserve_bintable=None, fits_wcs_frame=fits_wcs_frame
    )
    result._opaque_metadata = opaque_metadata
    return result


def image_read_legacy(
    uri: ResourcePathExpression,
    *,
    preserve_quantization: bool = False,
    ext: str | int = 1,
    fits_wcs_frame: Frame | None = None,
) -> Image:
    """Read a FITS file written by `lsst.afw.image.Image.writeFits`.

    Parameters
    ----------
    uri
        URI or file name.
    preserve_quantization
        If `True`, ensure that writing the image back out again will
        exactly preserve quantization-compressed pixel values.  This causes
        the arrays to be marked as read-only and stores the original binary
        table data for those planes in memory. If the `Image` is copied,
        the precompressed pixel values are not transferred to the copy.
    ext
        Name or index of the FITS HDU to read.
    fits_wcs_frame
        If not `None` and the HDU containing the image has a FITS WCS,
        attach a `SkyProjection` to the returned image by converting that
        WCS.
    """
    opaque_metadata = fits.FitsOpaqueMetadata()
    with ExitStack() as exit_stack:
        fs, fspath = ResourcePath(uri).to_fsspec()
        stream = exit_stack.enter_context(fs.open(fspath))
        hdu_list = exit_stack.enter_context(astropy.io.fits.open(stream))
        native_metadata = extract_legacy_primary_header(opaque_metadata, hdu_list[0].header)
        bintable_hdu: astropy.io.fits.BinTableHDU | None = None
        if preserve_quantization:
            bintable_stream = exit_stack.enter_context(fs.open(fspath))
            bintable_hdu_list = exit_stack.enter_context(
                astropy.io.fits.open(bintable_stream, disable_image_compression=True)
            )
            bintable_hdu = bintable_hdu_list[ext]
        result = image_read_legacy_hdu(
            hdu_list[ext], opaque_metadata, preserve_bintable=bintable_hdu, fits_wcs_frame=fits_wcs_frame
        )
        result._opaque_metadata = opaque_metadata
        result._metadata = native_metadata
    return result


def image_read_legacy_hdu(
    hdu: astropy.io.fits.ImageHDU | astropy.io.fits.CompImageHDU,
    opaque_metadata: fits.FitsOpaqueMetadata,
    *,
    preserve_bintable: astropy.io.fits.BinTableHDU | None,
    fits_wcs_frame: Frame | None = None,
) -> Image:
    """Read an image from an HDU written by `lsst.afw.image`.

    Parameters
    ----------
    hdu
        HDU holding the image pixels.  Its header is modified in place.
    opaque_metadata
        Metadata of the file being read, to which the cards of this HDU that
        are not interpreted are added.
    preserve_bintable
        The same HDU opened as a binary table, if the compressed pixel values
        are to be kept so the image can be written back out unchanged.
    fits_wcs_frame
        If not `None` and the HDU has a FITS WCS, attach a `SkyProjection` to
        the returned image by converting that WCS.
    """
    unit: astropy.units.UnitBase | None = None
    if (fits_unit := hdu.header.pop("BUNIT", None)) is not None:
        unit = parse_legacy_bunit(fits_unit, get_instrumental_unit(opaque_metadata))
    yx0 = fits.read_yx0(hdu.header)
    hdu.header.remove("LTV1", ignore_missing=True)
    hdu.header.remove("LTV2", ignore_missing=True)
    read_only: bool = False
    if preserve_bintable is not None:
        opaque_metadata.precompressed[hdu.name] = fits.PrecompressedImage.from_bintable(preserve_bintable)
        read_only = True
    sky_projection: SkyProjection | None = None
    if fits_wcs_frame is not None:
        try:
            fits_wcs = astropy.wcs.WCS(hdu.header)
        except KeyError:
            pass
        else:
            sky_projection = SkyProjection.from_fits_wcs(
                fits_wcs, pixel_frame=fits_wcs_frame, x0=yx0.x, y0=yx0.y
            )
    # FITS data is big-endian; uncompressed HDUs are returned that way.
    array = hdu.data.astype(hdu.data.dtype.newbyteorder("="), copy=False)
    image = Image(array, yx0=yx0, unit=unit, sky_projection=sky_projection)
    if read_only:
        image._array.flags["WRITEABLE"] = False
    fits.strip_wcs_cards(hdu.header)
    hdu.header.strip()
    hdu.header.remove("EXTTYPE", ignore_missing=True)
    hdu.header.remove("INHERIT", ignore_missing=True)
    hdu.header.remove("UZSCALE", ignore_missing=True)
    opaque_metadata.add_header(hdu.header)
    return image
