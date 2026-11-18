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

__all__ = ("Image", "ImageSerializationModel")

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from types import EllipsisType
from typing import TYPE_CHECKING, Any, ClassVar, final

import astropy.io.fits
import astropy.units
import astropy.wcs
import numpy as np
import numpy.typing as npt
import pydantic

from lsst.resources import ResourcePath, ResourcePathExpression

from . import fits
from ._generalized_image import GeneralizedImage
from ._geom import YX, Box
from ._transforms import Frame, GeneralFrame, SkyProjection, SkyProjectionSerializationModel
from .describe import DescribeOptions, FieldRole, Report, ReportField
from .serialization import (
    ArchiveTree,
    ArrayReferenceModel,
    ArrayReferenceQuantityModel,
    InlineArrayModel,
    InlineArrayQuantityModel,
    InputArchive,
    InvalidParameterError,
    MetadataValue,
    OutputArchive,
    no_header_updates,
)
from .utils import is_none

if TYPE_CHECKING:
    try:
        from lsst.afw.image import Image as LegacyImage
    except ImportError:
        type LegacyImage = Any  # type: ignore[no-redef]
    try:
        from galsim import Image as GalSimImage
    except ImportError:
        type GalSimImage = Any  # type: ignore[no-redef]

DEFAULT_PIXEL_FRAME = GeneralFrame(unit=astropy.units.pix)
"""The pixel-grid `Frame` assumed when reconstructing a `SkyProjection` from a
FITS header that does not otherwise identify its pixel frame, consistent with
the FITS standard's notion of a plain pixel axis.
"""


@final
class Image(GeneralizedImage):
    """A 2-d array that may be augmented with units and a nonzero origin.

    Parameters
    ----------
    array_or_fill
        Array or fill value for the image.  If a fill value, ``bbox`` or
        ``shape`` must be provided.
    bbox
        Bounding box for the image.
    yx0
        Logical coordinates of the first pixel in the array, ordered ``y``,
        ``x`` (unless an `XY` instance is passed).  Ignored if
        ``bbox`` is provided.  Defaults to zeros.
    shape
        Leading dimensions of the array, ordered ``y``, ``x`` (unless an `XY`
        instance is passed).   Only needed if ``array_or_fill`` is not an
        array and ``bbox`` is not provided.  Like the bbox, this does not
        include the last dimension of the array.
    dtype
        Pixel data type override.
    unit
        Units for the image's pixel values.
    sky_projection
        Projection that maps the pixel grid to the sky.
    metadata
        Arbitrary flexible metadata to associate with the image.

    Notes
    -----
    Indexing the `array` attribute of an `Image` does not take into account its
    ``yx0`` offset, but accessing a subimage by indexing an `Image` with a
    `Box` does, and the `bbox` of the subimage is set to match its location
    within the original image.

    Indexed assignment to a subimage requires consistency between the
    coordinate systems and units of both operands, but it will automatically
    select a subimage of the right-hand side and convert compatible units when
    possible.  In other words::

        a[box] = b

    is a shortcut for

        a[box].quantity = b[box].quantity

    An ellipsis (``...``) can be used instead of a `Box` to assign to the full
    image.
    """

    def __init__(
        self,
        array_or_fill: np.ndarray | int | float = 0,
        /,
        *,
        bbox: Box | None = None,
        yx0: Sequence[int] | None = None,
        shape: Sequence[int] | None = None,
        dtype: npt.DTypeLike | None = None,
        unit: astropy.units.UnitBase | None = None,
        sky_projection: SkyProjection[Any] | None = None,
        metadata: dict[str, MetadataValue] | None = None,
    ) -> None:
        super().__init__(metadata)
        if isinstance(array_or_fill, np.ndarray):
            if dtype is not None:
                array = np.array(array_or_fill, dtype=dtype, copy=None)
            else:
                array = array_or_fill
            if bbox is None:
                bbox = Box.from_shape(array.shape, start=yx0)
            elif bbox.shape != array.shape:
                raise ValueError(
                    f"Explicit bbox shape {bbox.shape} does not match array with shape {array.shape}."
                )
            if shape is not None and shape != array.shape:
                raise ValueError(f"Explicit shape {shape} does not match array with shape {array.shape}.")
        else:
            if bbox is None:
                if shape is None:
                    raise TypeError("No bbox, shape, or array provided.")
                bbox = Box.from_shape(shape, start=yx0)
            elif shape is not None and shape != bbox.shape:
                raise ValueError(f"Explicit shape {shape} does not match bbox shape {bbox.shape}.")
            array = np.full(bbox.shape, array_or_fill, dtype=dtype)
        self._array: np.ndarray = array
        self._bbox: Box = bbox
        self._unit = unit
        self._sky_projection = sky_projection

    @property
    def array(self) -> np.ndarray:
        """The low-level array (`numpy.ndarray`).

        Assigning to this attribute modifies the existing array in place; the
        bounding box and underlying data pointer are never changed.
        """
        return self._array

    @array.setter
    def array(self, value: np.ndarray | int | float) -> None:
        self._array[...] = value

    @property
    def quantity(self) -> astropy.units.Quantity:
        """The low-level array with units (`astropy.units.Quantity`).

        Assigning to this attribute modifies the existing array in place; the
        bounding box and underlying data pointer are never changed.
        """
        return astropy.units.Quantity(self._array, self._unit, copy=False)

    @quantity.setter
    def quantity(self, value: astropy.units.Quantity) -> None:
        self.quantity[...] = value

    @property
    def bbox(self) -> Box:
        """Bounding box for the image (`Box`)."""
        return self._bbox

    @property
    def unit(self) -> astropy.units.UnitBase | None:
        """Units for the image's pixel values (`astropy.units.Unit` or
        `None`).
        """
        return self._unit

    @property
    def sky_projection(self) -> SkyProjection[Any] | None:
        """The projection that maps this image's pixel grid to the sky
        (`SkyProjection` | `None`).

        Notes
        -----
        The pixel coordinates used by this projection account for the bounding
        box ``start``; they are not just array indices.
        """
        return self._sky_projection

    def __getitem__(self, bbox: Box | EllipsisType) -> Image:
        bbox, indices = self._handle_getitem_args(bbox)
        return self._transfer_metadata(
            Image(self._array[indices], bbox=bbox, unit=self._unit, sky_projection=self._sky_projection),
            bbox=bbox,
        )

    def __setitem__(self, bbox: Box | EllipsisType, value: Image) -> None:
        self[bbox].quantity[...] = value.quantity

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this image.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Rendering options.  ``"bbox"`` and ``"sky_projection"`` are
            recognized in `DescribeOptions.exclude`.
        """
        dtype_name = self.array.dtype.type.__name__
        # When a composite excludes the shared bbox, this image is a child that
        # only needs to convey its dtype, so it collapses to a single line.
        if "bbox" in options.exclude:
            return Report(
                type_name="Image",
                summary=f"(dtype {dtype_name})",
                inline=True,
            )
        children = {}
        if not options.brief and "sky_projection" not in options.exclude and self._sky_projection is not None:
            children["sky_projection"] = self._sky_projection._describe(options.for_child(), bbox=self._bbox)
        fields = [
            ReportField(
                label="array",
                value="<array>",
                repr_value="...",
                positional=True,
                role=FieldRole.REPR_ONLY,
            ),
            ReportField(label="bbox", value=self.bbox, repr_value=repr(self.bbox)),
            ReportField(label="dtype", value=str(self.array.dtype), repr_value=repr(self.array.dtype)),
        ]
        return Report(
            type_name="Image",
            summary=f"Image({self.bbox!s}, {dtype_name})",
            fields=fields,
            children=children,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Image):
            return NotImplemented
        return (
            self._bbox == other._bbox
            and self._unit == other._unit
            and np.array_equal(self._array, other._array, equal_nan=True)
        )

    def copy(self) -> Image:
        return self._transfer_metadata(
            Image(self._array.copy(), bbox=self._bbox, unit=self._unit, sky_projection=self._sky_projection),
            copy=True,
        )

    def padded_to(self, bbox: Box, fill: int | float = 0, *, always_copy: bool = False) -> Image:
        """Return a copy or subimage with the the given bbox, padding if
        necessary.

        Parameters
        ----------
        bbox
            Bounding box of the returned image.
        fill
            Value for padded pixels.
        always_copy
            If `True`, return a copy even if the ``bbox`` is strictly within
            ``self.bbox``.

        Raises
        ------
        NoOverlapError
            Raised if there is no overlap between ``self.bbox`` and ``bbox``.
        """
        if self.bbox.contains(bbox):
            if always_copy:
                return self[bbox].copy()
            return self[bbox]
        result = self._transfer_metadata(
            Image(
                fill, bbox=bbox, unit=self.unit, dtype=self.array.dtype, sky_projection=self.sky_projection
            ),
            copy=True,
        )
        overlap = bbox.intersection(self.bbox)
        result[overlap].array = self[overlap].array
        return result

    def view(
        self,
        *,
        unit: astropy.units.UnitBase | None | EllipsisType = ...,
        sky_projection: SkyProjection | None | EllipsisType = ...,
        yx0: Sequence[int] | EllipsisType = ...,
    ) -> Image:
        """Make a view of the image, with optional updates.

        Parameters
        ----------
        unit
            Units for the view's pixel values.  Defaults to the units of this
            image.
        sky_projection
            Projection that maps the pixel grid to the sky.  Defaults to the
            projection of this image.
        yx0
            Logical coordinates of the first pixel, ordered ``y``, ``x``.
            Defaults to the ``start`` of this image's bounding box.
        """
        if unit is ...:
            unit = self._unit
        if sky_projection is ...:
            sky_projection = self._sky_projection
        if yx0 is ...:
            yx0 = self._bbox.start
        return self._transfer_metadata(Image(self._array, yx0=yx0, unit=unit, sky_projection=sky_projection))

    def serialize[P: pydantic.BaseModel](
        self,
        archive: OutputArchive[P],
        *,
        update_header: Callable[[astropy.io.fits.Header], None] = no_header_updates,
        save_projection: bool = True,
        add_offset_wcs: str | None = "A",
        tile_shape: tuple[int, ...] | None = None,
        options_name: str | None = None,
    ) -> ImageSerializationModel[P]:
        """Serialize the image to an output archive.

        Parameters
        ----------
        archive
            Archive to write to.
        update_header
            A callback that will be given the FITS header for the HDU
            containing this image in order to add keys to it.  This callback
            may be provided but will not be called if the output format is not
            FITS.
        save_projection
            If `True`, save the `SkyProjection` attached to the image, if there
            is one.  This does not affect whether a FITS WCS corresponding to
            the projection is written (it always is, if available, and if
            ``add_offset_wcs`` is not ``" "``).
        add_offset_wcs
            A FITS WCS single-character suffix to use when adding a linear
            WCS that maps the FITS array to the logical pixel coordinates
            defined by ``bbox.start``.  Set to `None` to not write this WCS.
            If this is set to ``" "``, it will prevent the `SkyProjection` from
            being saved as a FITS WCS.
        tile_shape
            The recommended shape of each tile, if the archive will save
            the array in distinct tiles for faster subarray retrieval.
            This is a hint; archives are not required to use this value.
        options_name
            Use this name to look up archive options.
        """

        def _update_header(header: astropy.io.fits.Header) -> None:
            update_header(header)
            if self.unit is not None:
                try:
                    header["BUNIT"] = self.unit.to_string(format="fits")
                except ValueError:
                    # Units not supported by FITS; write it anyway because
                    # the accepted units are just a recommendation in the
                    # standard.
                    header["BUNIT"] = self.unit.to_string()
            if self.sky_projection is not None and add_offset_wcs != " ":
                if self.fits_wcs:
                    header.update(self.fits_wcs.to_header(relax=True))
            if add_offset_wcs is not None:
                fits.add_offset_wcs(header, x=self.bbox.x.start, y=self.bbox.y.start, key=add_offset_wcs)

        array_model = archive.add_array(
            self.array, update_header=_update_header, tile_shape=tile_shape, options_name=options_name
        )
        serialized_projection: SkyProjectionSerializationModel[P] | None = None
        if save_projection and self.sky_projection is not None:
            serialized_projection = archive.serialize_direct("sky_projection", self.sky_projection.serialize)
        data = array_model if self.unit is None else array_model.with_units(self.unit)
        return ImageSerializationModel.model_construct(
            data=data,
            yx0=list(self.bbox.start),
            sky_projection=serialized_projection,
            metadata=self._metadata,
        )

    @staticmethod
    def _get_archive_tree_type[P: pydantic.BaseModel](
        pointer_type: type[P],
    ) -> type[ImageSerializationModel[P]]:
        """Return the serialization model type for this object for an archive
        type that uses the given pointer type.
        """
        return ImageSerializationModel[pointer_type]  # type: ignore

    _archive_default_name: ClassVar[str] = "image"
    """The name this object should be serialized with when written as the
    top-level object.
    """

    @staticmethod
    def from_legacy(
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

    def to_legacy(self, *, copy: bool | None = None) -> LegacyImage:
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

    def to_galsim(self, *, copy: bool = False) -> GalSimImage:
        """Return a `galsim.Image` view or copy.

        Parameters
        ----------
        copy
            If `True`, deep-copy image the array, instead of making a view.

        Notes
        -----
        The returned image will not have a `galsim.BaseWCS` attached, even if
        `sky_projection` is not `None`.  This may change in the future.
        """
        from galsim import Image as GalSimImage

        return GalSimImage(self.array, xmin=self.bbox.x.min, ymin=self.bbox.y.min, copy=copy)

    @classmethod
    def from_hdu_list(
        cls,
        hdu_list: astropy.io.fits.HDUList,
        *,
        fits_wcs_frame: Frame | None = DEFAULT_PIXEL_FRAME,
    ) -> Image:
        """Reconstruct an `~lsst.images.Image` from a cut-down ``lsst.images``
        HDU list.

        This reads only the first two HDUs (the primary HDU and the image
        HDU), as written for the image-only cut-outs produced by
        ``dax_images_cutout``: a real ``lsst.images`` file with its JSON-tree,
        index, and any nested-archive HDUs dropped.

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
        result = cls._read_legacy_hdu(
            hdu_list[1], opaque_metadata, preserve_bintable=None, fits_wcs_frame=fits_wcs_frame
        )
        result._opaque_metadata = opaque_metadata
        return result

    @staticmethod
    def read_legacy(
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
            native_metadata = opaque_metadata.extract_legacy_primary_header(hdu_list[0].header)
            bintable_hdu: astropy.io.fits.BinTableHDU | None = None
            if preserve_quantization:
                bintable_stream = exit_stack.enter_context(fs.open(fspath))
                bintable_hdu_list = exit_stack.enter_context(
                    astropy.io.fits.open(bintable_stream, disable_image_compression=True)
                )
                bintable_hdu = bintable_hdu_list[ext]
            result = Image._read_legacy_hdu(
                hdu_list[ext], opaque_metadata, preserve_bintable=bintable_hdu, fits_wcs_frame=fits_wcs_frame
            )
            result._opaque_metadata = opaque_metadata
            result._metadata = native_metadata
        return result

    @staticmethod
    def _read_legacy_hdu(
        hdu: astropy.io.fits.ImageHDU | astropy.io.fits.CompImageHDU,
        opaque_metadata: fits.FitsOpaqueMetadata,
        *,
        preserve_bintable: astropy.io.fits.BinTableHDU | None,
        fits_wcs_frame: Frame | None = None,
    ) -> Image:
        unit: astropy.units.UnitBase | None = None
        if (fits_unit := hdu.header.pop("BUNIT", None)) is not None:
            unit = fits.parse_legacy_bunit(fits_unit, opaque_metadata.get_instrumental_unit())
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


class ImageSerializationModel[P: pydantic.BaseModel](ArchiveTree):
    """Pydantic model used to represent the serialized form of an `.Image`."""

    SCHEMA_NAME: ClassVar[str] = "image"
    SCHEMA_VERSION: ClassVar[str] = "1.0.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    PUBLIC_TYPE: ClassVar[type] = Image

    data: ArrayReferenceQuantityModel | ArrayReferenceModel | InlineArrayModel | InlineArrayQuantityModel = (
        pydantic.Field(description="Reference to pixel data.")
    )
    yx0: list[int] = pydantic.Field(
        description="Coordinate of the first pixels in the array, ordered (y, x)."
    )
    sky_projection: SkyProjectionSerializationModel[P] | None = pydantic.Field(
        default=None,
        exclude_if=is_none,
        description="Projection that maps the logical pixel grid onto the sky.",
    )

    @property
    def bbox(self) -> Box:
        """The bounding box of the image."""
        match self.data:
            case ArrayReferenceQuantityModel() | InlineArrayQuantityModel():
                shape = self.data.value.shape
            case ArrayReferenceModel() | InlineArrayModel():
                shape = self.data.shape
        return Box.from_shape(shape, self.yx0)

    @property
    def unit(self) -> astropy.units.UnitBase | None:
        """The units of the pixel values, if any."""
        match self.data:
            case ArrayReferenceQuantityModel() | InlineArrayQuantityModel():
                return self.data.unit
        return None

    @property
    def array_model(self) -> ArrayReferenceModel | InlineArrayModel:
        """The model of the pixel array, without any units."""
        match self.data:
            case ArrayReferenceQuantityModel() | InlineArrayQuantityModel():
                return self.data.value
        return self.data

    def deserialize(
        self,
        archive: InputArchive[Any],
        *,
        bbox: Box | None = None,
        strip_header: Callable[[astropy.io.fits.Header], None] = no_header_updates,
        **kwargs: Any,
    ) -> Image:
        """Deserialize an image from an input archive.

        Parameters
        ----------
        archive
            Archive to read from.
        bbox
            Bounding box of a subimage to read instead.
        strip_header
            A callable that strips out any FITS header cards added by the
            ``update_header`` argument in the corresponding call to
            `Image.serialize`.
        **kwargs
            Unsupported keyword arguments are accepted only to provide better
            error messages (raising `serialization.InvalidParameterError`).
        """
        if kwargs:
            raise InvalidParameterError(f"Unrecognized parameters for Image: {set(kwargs.keys())}.")
        array_model = self.array_model
        unit = self.unit

        def _strip_header(header: astropy.io.fits.Header) -> None:
            if unit is not None:
                header.pop("BUNIT", None)
            fits.strip_wcs_cards(header)
            strip_header(header)

        slices = bbox.slice_within(self.bbox) if bbox is not None else ...
        array = archive.get_array(array_model, strip_header=_strip_header, slices=slices)
        if not array.flags.owndata:
            # Some backends return a view of an internal read buffer (a FITS
            # section slice, inline JSON); copy the pixels.
            array = array.copy()
        sky_projection = self.sky_projection.deserialize(archive) if self.sky_projection is not None else None
        return Image(
            array,
            yx0=self.yx0 if bbox is None else bbox.start,
            unit=unit,
            sky_projection=sky_projection,
        )._finish_deserialize(self)

    def deserialize_component(self, component: str, archive: InputArchive[Any], **kwargs: Any) -> Any:
        if kwargs:
            raise InvalidParameterError(f"Unsupported parameters for Image components: {set(kwargs.keys())}.")
        return super().deserialize_component(component, archive)
