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
    "Mask",
    "MaskPlane",
    "MaskPlaneBit",
    "MaskSchema",
    "MaskSerializationModel",
    "get_legacy_deep_coadd_mask_planes",
    "get_legacy_difference_image_mask_planes",
    "get_legacy_non_cell_coadd_mask_planes",
    "get_legacy_optional_mask_planes",
    "get_legacy_template_mask_planes",
    "get_legacy_visit_image_mask_planes",
)

import dataclasses

import math

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Set

from types import EllipsisType

from typing import TYPE_CHECKING, Any, ClassVar, cast

import astropy.io.fits

import astropy.wcs

import numpy as np

import numpy.typing as npt

import pydantic

from lsst.resources import ResourcePath, ResourcePathExpression

from . import fits

from ._generalized_image import GeneralizedImage

from ._geom import YX, Box, NoOverlapError

from ._transforms import Frame, SkyProjection, SkyProjectionSerializationModel

from .describe import DescribableMixin, DescribeOptions, FieldRole, Report, ReportField, ReportTable

from .serialization import (
    ArchiveReadError,
    ArchiveTree,
    ArrayReferenceModel,
    InlineArrayModel,
    InputArchive,
    IntegerType,
    InvalidParameterError,
    MetadataValue,
    NumberType,
    OutputArchive,
    is_integer,
    no_header_updates,
)

from .utils import is_none

if TYPE_CHECKING:
    try:
        from lsst.afw.image import Mask as LegacyMask
    except ImportError:
        type LegacyMask = Any  # type: ignore[no-redef]

@dataclasses.dataclass(frozen=True)
class MaskPlane:

    @classmethod
    def read_legacy(cls, header: astropy.io.fits.Header, *, strip: bool = True) -> dict[str, int]:
        """Read mask plane descriptions written by
        `lsst.afw.image.Mask.writeFits`.

        Parameters
        ----------
        header
            FITS header.
        strip
            If `True` (default), delete the ``MP_`` cards from the header after
            reading them, as appropriate when the mask is being reinterpreted
            for new code only.  If `False`, leave them in place so they can be
            propagated for backwards compatibility (re-indexed to the new
            schema by the caller).

        Returns
        -------
        `dict` [`str`, `int`]
            A dictionary mapping mask plane name to integer bit index.
        """
        result: dict[str, int] = {}
        for card in list(header.cards):
            if card.keyword.startswith("MP_"):
                result[card.keyword.removeprefix("MP_")] = card.value
                if strip:
                    del header[card.keyword]
        return result

class Mask(GeneralizedImage):

    @staticmethod
    def from_legacy(
        legacy: Any,
        plane_map: Mapping[str, MaskPlane] | None = None,
        *,
        sky_projection: SkyProjection[Any] | None = None,
    ) -> Mask:
        """Convert from an `lsst.afw.image.Mask` instance.

        Parameters
        ----------
        legacy
            An `lsst.afw.image.Mask` instance.  This will not share pixel
            data with the new object.
        plane_map
            A mapping from legacy mask plane name to the new plane name and
            description.  If not provided, the right legacy mask plane will be
            guessed, but this can depend on which mask planes the legacy
            mask actually has set.  Planes from
            `get_legacy_optional_mask_planes` are added when the legacy mask
            defines them and has pixels set in them.
        sky_projection
            Projection from pixels to sky.

        Returns
        -------
        `Mask`
            Converted mask.
        """
        return Mask._from_legacy_array(
            legacy.array,
            legacy.getMaskPlaneDict(),
            yx0=YX(y=legacy.getY0(), x=legacy.getX0()),
            plane_map=plane_map,
            sky_projection=sky_projection,
        )

    def to_legacy(self, plane_map: Mapping[str, MaskPlane] | None = None) -> Any:
        """Convert to an `lsst.afw.image.Mask` instance.

        The pixel data will not be shared between the two objects.

        Parameters
        ----------
        plane_map
            A mapping from legacy mask plane name to the new plane name and
            description.  Schema planes the map does not name are written
            under their own names.  If not provided, every schema plane is
            written under its own name.

        Returns
        -------
        `lsst.afw.image.Mask`
            Converted mask.
        """
        import lsst.afw.image
        import lsst.geom

        result = lsst.afw.image.Mask(self.bbox.to_legacy())
        if plane_map is None:
            plane_map = {plane.name: plane for plane in self.schema if plane is not None}

        # Add a legacy plane to ``result`` and return its bitmask.
        def add_legacy_plane(old_name: str) -> int:
            return _legacy_bitmask(result.addMaskPlane(old_name))

        written: set[str] = set()
        for old_name, new_plane in plane_map.items():
            old_bitmask = add_legacy_plane(old_name)
            if new_plane in self.schema:
                result.array[self.get(new_plane.name)] |= old_bitmask
                written.add(new_plane.name)
        # Write schema planes the map does not name under their own names.
        for plane in self.schema:
            if plane is None or plane.name in written:
                continue
            result.array[self.get(plane.name)] |= add_legacy_plane(plane.name)
        return result

    @staticmethod
    def _from_legacy_array(
        array2d: np.ndarray,
        old_planes: Mapping[str, int],
        *,
        yx0: YX[int],
        plane_map: Mapping[str, MaskPlane] | None = None,
        sky_projection: SkyProjection | None = None,
    ) -> Mask:
        plane_map = _resolve_legacy_plane_map(plane_map, old_planes, array2d)
        planes: list[MaskPlane] = list(plane_map.values())
        new_name_to_old_bitmask: dict[str, int] = {}
        for old_name, old_bit in old_planes.items():
            old_bitmask = _legacy_bitmask(old_bit)
            if new_plane := plane_map.get(old_name):
                # Already added to 'planes' at initialization.
                new_name_to_old_bitmask[new_plane.name] = old_bitmask
            else:
                if n_orphaned := np.count_nonzero(array2d & old_bitmask):
                    raise RuntimeError(
                        f"Legacy mask plane {old_name!r} is not remapped, "
                        f"but {n_orphaned} pixels have this bit set."
                    )
        schema = MaskSchema(planes)
        mask = Mask(0, schema=schema, yx0=yx0, shape=array2d.shape, sky_projection=sky_projection)
        for new_name, old_bitmask in new_name_to_old_bitmask.items():
            mask.set(new_name, array2d & old_bitmask)
        return mask

    @staticmethod
    def read_legacy(
        uri: ResourcePathExpression,
        *,
        plane_map: Mapping[str, MaskPlane] | None = None,
        ext: str | int = 1,
        fits_wcs_frame: Frame | None = None,
    ) -> Mask:
        """Read a FITS file written by `lsst.afw.image.Mask.writeFits`.

        Parameters
        ----------
        uri
            URI or file name.
        plane_map
            A mapping from legacy mask plane name to the new plane name and
            description.  If not provided, the right legacy mask plane will be
            guessed, but this can depend on which mask planes the legacy
            mask actually has set.  Planes from
            `get_legacy_optional_mask_planes` are added when the legacy mask
            defines them and has pixels set in them.
        ext
            Name or index of the FITS HDU to read.
        fits_wcs_frame
            If not `None` and the HDU containing the mask has a FITS WCS,
            attach a `SkyProjection` to the returned mask by converting that
            WCS.

        Returns
        -------
        `Mask`
            Mask read from the file.
        """
        opaque_metadata = fits.FitsOpaqueMetadata()
        fs, fspath = ResourcePath(uri).to_fsspec()
        with fs.open(fspath) as stream, astropy.io.fits.open(stream) as hdu_list:
            native_metadata = opaque_metadata.extract_legacy_primary_header(hdu_list[0].header)
            result = Mask._read_legacy_hdu(
                hdu_list[ext], opaque_metadata, plane_map=plane_map, fits_wcs_frame=fits_wcs_frame
            )
            result._opaque_metadata = opaque_metadata
            result._metadata = native_metadata
        return result

    @staticmethod
    def _read_legacy_hdu(
        hdu: astropy.io.fits.ImageHDU | astropy.io.fits.CompImageHDU | astropy.io.fits.BinTableHDU,
        opaque_metadata: fits.FitsOpaqueMetadata,
        plane_map: Mapping[str, MaskPlane] | None = None,
        fits_wcs_frame: Frame | None = None,
        strip_legacy_planes: bool = True,
    ) -> Mask:
        if isinstance(hdu, astropy.io.fits.BinTableHDU):
            hdu = astropy.io.fits.CompImageHDU(bintable=hdu)
        yx0 = fits.read_yx0(hdu.header)
        hdu.header.remove("LTV1", ignore_missing=True)
        hdu.header.remove("LTV2", ignore_missing=True)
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
        if any(card.keyword.startswith("MSKN") for card in hdu.header.cards):
            # New ``lsst.images`` form: plane definitions are self-describing
            # via MSKN/MSKM/MSKD cards, so no plane_map is needed.  The on-disk
            # array packs every plane into one element; ``set`` repacks each
            # plane into the (default uint8) in-memory layout by name.
            schema = MaskSchema.from_fits_header(hdu.header)
            mask = Mask(0, schema=schema, yx0=yx0, shape=hdu.data.shape, sky_projection=sky_projection)
            for n, plane in enumerate(schema):
                if plane is not None:
                    mask.set(plane.name, hdu.data & hdu.header.get(f"MSKM{n:04d}", 1 << n))
            schema.strip_header(hdu.header)
        else:
            # Legacy ``lsst.afw.image`` form: bit indices in MP_* cards are
            # mapped to new planes via ``plane_map``.
            old_planes = MaskPlane.read_legacy(hdu.header, strip=strip_legacy_planes)
            resolved_map = _resolve_legacy_plane_map(plane_map, old_planes, hdu.data)
            mask = Mask._from_legacy_array(
                hdu.data, old_planes, yx0=yx0, plane_map=resolved_map, sky_projection=sky_projection
            )
            if not strip_legacy_planes:
                # Keep the MP_ cards for backwards compatibility, but re-index
                # them to the (reshuffled) positions of the new schema so a
                # legacy reader sees each plane at the bit it is actually
                # packed into on disk.
                _reindex_legacy_plane_cards(hdu.header, old_planes, resolved_map, mask.schema)
        fits.strip_wcs_cards(hdu.header)
        hdu.header.strip()
        hdu.header.remove("EXTTYPE", ignore_missing=True)
        hdu.header.remove("INHERIT", ignore_missing=True)
        # afw set BUNIT on masks because of limitations in how FITS
        # metadata is handled there.
        hdu.header.remove("BUNIT", ignore_missing=True)
        opaque_metadata.add_header(hdu.header)
        return mask

def get_legacy_visit_image_mask_planes() -> dict[str, MaskPlane]:
    """Return a mapping from legacy mask plane name to `MaskPlane` instance
    for LSST visit images, c. DP2.
    """
    return {
        "BAD": MaskPlane("BAD", "Bad pixel in the instrument, including bad amplifiers."),
        "SAT": MaskPlane(
            "SATURATED", "Pixel was saturated or affected by saturation in a neighboring pixel."
        ),
        "INTRP": MaskPlane("INTERPOLATED", "Original pixel value was interpolated."),
        "CR": MaskPlane("COSMIC_RAY", "A cosmic ray affected this pixel."),
        "EDGE": MaskPlane(
            "DETECTION_EDGE",
            "Pixel was too close to the edge to be considered for detection, "
            "due to the finite size of the detection kernel.",
        ),
        "DETECTED": MaskPlane("DETECTED", "Pixel was part of a detected source."),
        "SUSPECT": MaskPlane("SUSPECT", "Pixel was close to the saturation level. "),
        "NO_DATA": MaskPlane("NO_DATA", "No data was available for this pixel."),
        "VIGNETTED": MaskPlane("VIGNETTED", "Pixel was vignetted by the optics."),
        "PARTLY_VIGNETTED": MaskPlane("PARTLY_VIGNETTED", "Pixel was partly vignetted by the optics."),
        "CROSSTALK": MaskPlane("CROSSTALK", "Pixel was affected by crosstalk and corrected accordingly."),
        "ITL_DIP": MaskPlane(
            "ITL_DIP", "Pixel was affected by a dark vertical trail from a bright source, on an ITL CCD."
        ),
        "NOT_DEBLENDED": MaskPlane(
            "NOT_DEBLENDED",
            "Pixel belonged to a detection that was not deblended, usually due to size limits.",
        ),
        "SPIKE": MaskPlane(
            "SPIKE", "Pixel is in the neighborhood of a diffraction spike from a bright star."
        ),
        "UNMASKEDNAN": MaskPlane("UNMASKED_NAN", "Pixel was found to be NaN unexpectedly."),
    }

def get_legacy_difference_image_mask_planes() -> dict[str, MaskPlane]:
    """Return a mapping from legacy mask plane name to `MaskPlane` instance
    for LSST difference images, c. DP2.
    """
    result = get_legacy_visit_image_mask_planes()
    result["DETECTED_NEGATIVE"] = MaskPlane(
        "DETECTED_NEGATIVE", "Pixel was part of a detected source with negative flux."
    )
    result["SAT_TEMPLATE"] = MaskPlane("SAT_TEMPLATE", "Template pixel was saturated.")
    result["HIGH_VARIANCE"] = MaskPlane(
        "HIGH_VARIANCE", "Template pixel had fewer-than-usual input epochs and hence high noise."
    )
    result["STREAK"] = MaskPlane(
        "STREAK", "An extended streak (probably an artificial satellite) affected this pixel."
    )
    result["REJECTED_TEMPLATE"] = MaskPlane(
        "REJECTED_TEMPLATE",
        "Pixel is in a region of the template that can't be psf-matched to the science image. "
        "DiaSources detected here are likely subtraction artifacts.",
    )
    return result

def get_legacy_deep_coadd_mask_planes() -> dict[str, MaskPlane]:
    """Return a mapping from legacy mask plane name to `MaskPlane` instance
    for LSST deep coadds, c. DP2.
    """
    return {
        "NO_DATA": MaskPlane("NO_DATA", "No data was available for this pixel."),
        "INTRP": MaskPlane("INTERPOLATED", "Pixel value is the result of interpolating nearby good pixels."),
        "CR": MaskPlane(
            "COSMIC_RAY",
            "A cosmic ray affected this pixel on at least one input image (and was interpolated).",
        ),
        "SAT": MaskPlane(
            "SATURATED",
            "More than 10% of the potential input visits had a saturated pixel at this location "
            "('potential' because saturated pixel values are not actually propagated to the coadd). "
            "SATURATED always implies REJECTED, and is often a reason for NO_DATA.",
        ),
        "EDGE": MaskPlane(
            "DETECTION_EDGE",
            "Pixel was too close to the edge of the patch to be considered for detection, "
            "due to the finite size of the detection kernel.",
        ),
        "CLIPPED": MaskPlane(
            "CLIPPED",
            "Region was identified as a probable artifact when comparing multiple single-visit warps. "
            "CLIPPED always implies REJECTED.",
        ),
        "REJECTED": MaskPlane(
            "REJECTED",
            "At least one input visit was left out of the coadd for this pixel due to masking. "
            "REJECTED always implies INEXACT_PSF.",
        ),
        "DETECTED": MaskPlane("DETECTED", "Pixel was part of a detected source."),
        "INEXACT_PSF": MaskPlane(
            "INEXACT_PSF",
            "The set of visits contributing to this pixel differs from the set of visits "
            "contributing to the PSF model for its cell.",
        ),
    }

def get_legacy_non_cell_coadd_mask_planes() -> dict[str, MaskPlane]:
    """Return a mapping from legacy mask plane name to `MaskPlane` instance
    for LSST non-cell coadds such as ``template_coadd`` in DP2, and all
    DP1 coadds.

    These coadds carry the visit-level planes propagated from their input
    warps in addition to the coadd-specific planes, and flag chip edges with
    ``SENSOR_EDGE`` (cell coadds use ``CELL_EDGE`` instead).
    """
    result = get_legacy_deep_coadd_mask_planes()
    result["BAD"] = MaskPlane("BAD", "Bad pixel in the instrument, including bad amplifiers.")
    result["SUSPECT"] = MaskPlane("SUSPECT", "Pixel was close to the saturation level.")
    result["CROSSTALK"] = MaskPlane("CROSSTALK", "Pixel was affected by crosstalk and corrected accordingly.")
    result["DETECTED_NEGATIVE"] = MaskPlane(
        "DETECTED_NEGATIVE", "Pixel was part of a detected source with negative flux."
    )
    result["NOT_DEBLENDED"] = MaskPlane(
        "NOT_DEBLENDED",
        "Pixel belonged to a detection that was not deblended, usually due to size limits.",
    )
    result["UNMASKEDNAN"] = MaskPlane("UNMASKED_NAN", "Pixel was found to be NaN unexpectedly.")
    result["SENSOR_EDGE"] = MaskPlane(
        "SENSOR_EDGE",
        "Pixel is near the edge of a contributing sensor/chip, so the coadd PSF is discontinuous there.",
    )
    return result

def get_legacy_template_mask_planes() -> dict[str, MaskPlane]:
    """Return a mapping from legacy mask plane name to `MaskPlane` instance
    for image differencing template images.

    Returns
    -------
    plane_map : `dict` [`str`, `MaskPlane`]
        Mapping from legacy mask plane name to the plane it becomes.
    """
    result = get_legacy_non_cell_coadd_mask_planes()
    result["HIGH_VARIANCE"] = MaskPlane(
        "HIGH_VARIANCE", "Template pixel had fewer-than-usual input epochs and hence high noise."
    )
    result["REJECTED_TEMPLATE"] = MaskPlane(
        "REJECTED_TEMPLATE",
        "Pixel is in a region of the template that can't be psf-matched to the science image. "
        "DiaSources detected here are likely subtraction artifacts.",
    )
    return result

def get_legacy_optional_mask_planes() -> dict[str, MaskPlane]:
    """Return a mapping from legacy mask plane name to `MaskPlane` instance
    for the planes that only some images carry.

    Source injection defines these planes, but otherwise they are not used.

    Returns
    -------
    plane_map : `dict` [`str`, `MaskPlane`]
        Mapping from legacy mask plane name to the plane it becomes.
    """
    return {
        "INJECTED": MaskPlane(
            "INJECTED", "Pixel was affected by a synthetic source injected into the image."
        ),
        "INJECTED_CORE": MaskPlane(
            "INJECTED_CORE", "Pixel is in the core of a synthetic source injected into the image."
        ),
        "INJECTED_TEMPLATE": MaskPlane(
            "INJECTED_TEMPLATE", "Pixel was affected by a synthetic source injected into the template."
        ),
        "INJECTED_CORE_TEMPLATE": MaskPlane(
            "INJECTED_CORE_TEMPLATE",
            "Pixel is in the core of a synthetic source injected into the template.",
        ),
    }

def _legacy_bitmask(old_bit: int) -> int:
    """Return the bitmask that selects a legacy mask plane's bit."""
    old_bitmask = 1 << old_bit
    if old_bitmask == 2147483648:
        # afw uses int32 masks, but relies on overflow wrapping, which
        # numpy doesn't like.
        old_bitmask = -2147483648
    return old_bitmask

def _resolve_legacy_plane_map(
    plane_map: Mapping[str, MaskPlane] | None,
    old_planes: Mapping[str, int],
    array: np.ndarray,
) -> dict[str, MaskPlane]:
    """Return the plane map to convert a legacy mask array with.

    Parameters
    ----------
    plane_map
        Map given by the caller, or `None` to guess one from ``old_planes``.
    old_planes
        Mapping from legacy mask plane name to its bit index.
    array
        Legacy mask array, read to see which optional planes are in use.

    Returns
    -------
    plane_map
        The given (or guessed) map, plus the planes of
        `get_legacy_optional_mask_planes` that ``array`` has pixels set in.
    """
    resolved = dict(plane_map) if plane_map is not None else _guess_legacy_plane_map(old_planes)
    for old_name, plane in get_legacy_optional_mask_planes().items():
        if old_name in resolved or (old_bit := old_planes.get(old_name)) is None:
            continue
        if np.any(array & _legacy_bitmask(old_bit)):
            resolved[old_name] = plane
    return resolved

def _guess_legacy_plane_map(old_planes: Mapping[str, int]) -> dict[str, MaskPlane]:
    """Guess which of the ``get_legacy_*_plane_map`` created the given mask
    plane dictionary and call it.
    """
    if "SAT_TEMPLATE" in old_planes:
        return get_legacy_difference_image_mask_planes()
    if "INEXACT_PSF" in old_planes:
        # Both cell and non-cell coadds have INEXACT_PSF, but only non-cell
        # (assemble_coadd) coadds flag chip edges with SENSOR_EDGE; cell coadds
        # use CELL_EDGE.
        if "SENSOR_EDGE" in old_planes:
            if "HIGH_VARIANCE" in old_planes:
                return get_legacy_template_mask_planes()
            return get_legacy_non_cell_coadd_mask_planes()
        return get_legacy_deep_coadd_mask_planes()
    return get_legacy_visit_image_mask_planes()

def _reindex_legacy_plane_cards(
    header: astropy.io.fits.Header,
    old_planes: Mapping[str, int],
    plane_map: Mapping[str, MaskPlane],
    schema: MaskSchema,
) -> None:
    """Rewrite retained legacy ``MP_`` cards in place to match a reshuffled
    schema.

    Parameters
    ----------
    header
        Header whose ``MP_`` cards are updated in place.
    old_planes
        Mapping from legacy mask plane name to its original (on-disk) bit
        index, as returned by `MaskPlane.read_legacy`.
    plane_map
        Mapping from legacy mask plane name to the `MaskPlane` it was remapped
        to in ``schema``.
    schema
        The reconstructed schema that defines the new bit positions.

    Notes
    -----
    Each ``MP_<legacy name>`` card is set to the index that its remapped plane
    occupies in ``schema`` (equivalently, the ``MSKN`` index written on
    serialization).  Cards for legacy planes that are not represented in the
    new schema are removed, since they no longer correspond to any stored bit.
    Legacy masks have at most 31 planes, so every plane maps to a single bit in
    one on-disk element and the index is unambiguous.
    """
    new_index = {plane.name: n for n, plane in enumerate(schema) if plane is not None}
    for old_name in old_planes:
        keyword = f"MP_{old_name}"
        new_plane = plane_map.get(old_name)
        if new_plane is not None and (index := new_index.get(new_plane.name)) is not None:
            header[keyword] = index
        else:
            del header[keyword]

def _strip_legacy_plane_cards(header: astropy.io.fits.Header) -> None:
    """Remove all legacy ``MP_*`` mask-plane cards from a FITS header.

    These are written only so that legacy tooling can read masks reconstructed
    from legacy cutouts; the ``lsst.images`` reader uses the serialized schema
    instead, so it strips them rather than carrying them as opaque metadata.
    """
    for keyword in [card.keyword for card in header.cards if card.keyword.startswith("MP_")]:
        del header[keyword]
