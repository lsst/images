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

__all__ = ("CellCoadd", "CellCoaddSerializationModel")

import functools
from collections.abc import Callable, Mapping, Sequence
from types import EllipsisType
from typing import TYPE_CHECKING, Any, ClassVar, cast

import astropy.io.fits
import astropy.units
import astropy.wcs
import numpy as np
import pydantic
from tadpl import (
    YX,
    BackgroundMap,
    BackgroundMapSerializationModel,
    Box,
    Image,
    ImageSerializationModel,
    Mask,
    MaskedImage,
    MaskedImageSerializationModel,
    MaskPlane,
    MaskSchema,
    MaskSerializationModel,
    SkyProjection,
    SkyProjectionSerializationModel,
    TractFrame,
)
from tadpl.cells import CellGrid, CellGridBounds
from tadpl.describe import DescribeOptions, FieldRole, Report, ReportField
from tadpl.serialization import (
    ArrayReferenceModel,
    InlineArrayModel,
    InputArchive,
    InvalidParameterError,
    OutputArchive,
)

from .._legacy_methods._cell_grid import cell_grid_from_legacy, cell_grid_to_legacy, cell_ij_to_legacy
from .._legacy_methods._geom import box_from_legacy, box_to_legacy, to_legacy_int_extent
from .._legacy_methods._image import image_from_legacy, image_to_legacy
from .._legacy_methods._mask import (
    get_legacy_deep_coadd_mask_planes,
    get_legacy_non_cell_coadd_mask_planes,
    mask_from_legacy,
    mask_to_legacy,
)
from .._legacy_methods._masked_image import fill_legacy_metadata, masked_image_to_legacy
from .._legacy_methods._transforms._sky_projection import sky_projection_from_legacy, sky_projection_to_legacy
from .._legacy_methods.fields._base import make_legacy_photo_calib
from .._legacy_methods.fields._concrete import field_from_legacy_photo_calib
from ._aperture_corrections import (
    CellApertureCorrectionMapSerializationModel,
    CellField,
    approximate_aperture_corrections_from_legacy,
)
from ._patch_definition import PatchDefinition
from ._provenance import CoaddProvenance, CoaddProvenanceSerializationModel
from ._psf import CellPointSpreadFunction, CellPointSpreadFunctionSerializationModel

if TYPE_CHECKING:
    try:
        from lsst.afw.image import Exposure as LegacyExposure
        from lsst.cell_coadds import MultipleCellCoadd as LegacyMultipleCellCoadd
        from lsst.skymap import TractInfo
    except ImportError:
        type LegacyExposure = Any  # type: ignore[no-redef]
        type LegacyMultipleCellCoadd = Any  # type: ignore[no-redef]
        type TractInfo = Any  # type: ignore[no-redef]


class CellCoadd(MaskedImage):
    """A coadd comprised of cells on a regular grid.

    Parameters
    ----------
    image
        The main image plane.  If this has a `~tadpl.SkyProjection`, it will be
        used for all planes unless a ``sky_projection`` is passed separately.
    mask
        A bitmask image that annotates the main image plane.  Must have the
        same bounding box as ``image`` if provided.  Any attached
        ``sky_projection`` is replaced (possibly by `None`).
    variance
        The per-pixel uncertainty of the main image as an image of variance
        values.  Must have the same bounding box as ``image`` if provided, and
        its units must be the square of ``image.unit`` or `None`.
        Values default to ``1.0``.  Any attached ``sky_projection`` is replaced
        (possibly by `None`).
    mask_fractions
        A mapping from an input-image mask plane name to an image of the
        weights sums of that plane.
    noise_realizations
        A sequence of images with Monte Carlo realizations of the noise in
        the coadd.
    mask_schema
        Schema for the mask plane.  Must be provided if and only if ``mask`` is
        not provided.
    sky_projection
        Projection that maps the pixel grid to the sky.  Can only be `None` if
        a projection is already attached to ``image``.
    band
        Name of the band.
    psf
        Effective point-spread function for the coadd.  The missing cells
        reported by ``psf.bounds`` are assumed to apply to all image data for
        that cell as well (i.e. there is a PSF for a cell if and only if
        there is image data for that cell).
    aperture_corrections
        Aperture corrections for different photometry algorithms.  A name that
        maps to `None` has no usable value in any cell.
    patch
        Identifiers and geometry of the full patch, if the image is confined
        to a single patch.  When present, the cell grid of the PSF and
        provenance (if provideD) must be the full patch grid, even if its
        bounds select a subset of that area.
    provenance
        Information about the images that went into the coadd.
    backgrounds
        Background models associated with this image.
    """

    def __init__(
        self,
        image: Image,
        *,
        mask: Mask | None = None,
        variance: Image | None = None,
        mask_fractions: Mapping[str, Image] | None = None,
        noise_realizations: Sequence[Image] = (),
        mask_schema: MaskSchema | None = None,
        sky_projection: SkyProjection[TractFrame] | None = None,
        band: str | None = None,
        psf: CellPointSpreadFunction,
        aperture_corrections: Mapping[str, CellField | None] | None = None,
        patch: PatchDefinition | None = None,
        provenance: CoaddProvenance | None = None,
        backgrounds: BackgroundMap | None = None,
    ) -> None:
        super().__init__(
            image,
            mask=mask,
            variance=variance,
            mask_schema=mask_schema,
            sky_projection=sky_projection,
        )
        if self.image.unit is None:
            raise TypeError("The image component of a CellCoadd must have units.")
        if self.image.sky_projection is None:
            raise TypeError("The sky_projection component of a CellCoadd cannot be None.")
        if not isinstance(self.image.sky_projection.pixel_frame, TractFrame):
            raise TypeError("The sky_projection's pixel frame must be a TractFrame for CellCoadd.")
        self._mask_fractions = dict(mask_fractions) if mask_fractions is not None else {}
        self._noise_realizations = list(noise_realizations)
        self._band = band
        if psf.bounds.bbox != self.bbox:
            psf = psf[self.bbox.intersection(psf.bounds.bbox)]
        self._psf = psf
        self._aperture_corrections = dict(aperture_corrections) if aperture_corrections is not None else {}
        for ap_corr_name, ap_corr_field in self._aperture_corrections.items():
            if ap_corr_field is not None and ap_corr_field.bounds.grid != self.grid:
                raise ValueError(
                    f"Grids for cell PSF and {ap_corr_name} aperture corrections are not consistent."
                )
        self._patch = patch
        self._provenance = provenance
        if self._provenance and not self._patch:
            raise TypeError("A CellCoadd cannot carry provenance without a patch definition.")
        self._backgrounds = backgrounds if backgrounds is not None else BackgroundMap()

    @property
    def skymap(self) -> str:
        """Name of the skymap (`str`)."""
        return self.sky_projection.pixel_frame.skymap

    @property
    def tract(self) -> int:
        """ID of the tract (`int`)."""
        return self.sky_projection.pixel_frame.tract

    @property
    def patch(self) -> PatchDefinition:
        """Identifiers and geometry of the full patch, if the image is confined
        to a single patch (`PatchDefinition`).
        """
        if self._patch is None:
            raise AttributeError("Coadd has no patch information.")
        return self._patch

    @property
    def band(self) -> str | None:
        """Name of the band (`str` or `None`)."""
        return self._band

    @property
    def mask_fractions(self) -> Mapping[str, Image]:
        """A mapping from an input-image mask plane name to an image of the
        weights sums of that plane
        (`~collections.abc.Mapping` [`str`, `~tadpl.Image`]).
        """
        return self._mask_fractions

    @property
    def noise_realizations(self) -> Sequence[Image]:
        """A sequence of images with Monte Carlo realizations of the noise in
        the coadd (`~collections.abc.Sequence` [`~tadpl.Image`]).
        """
        return self._noise_realizations

    @property
    def unit(self) -> astropy.units.UnitBase:
        """The units of the image plane (`astropy.units.Unit`)."""
        return cast(astropy.units.UnitBase, super().unit)

    @property
    def sky_projection(self) -> SkyProjection[TractFrame]:
        """The projection that maps the pixel grid to the sky
        (`~tadpl.SkyProjection` [`~tadpl.TractFrame`]).
        """
        return cast(SkyProjection[TractFrame], super().sky_projection)

    @property
    def psf(self) -> CellPointSpreadFunction:
        """Effective point-spread function for the coadd
        (`CellPointSpreadFunction`).
        """
        return self._psf

    @property
    def aperture_corrections(self) -> Mapping[str, CellField | None]:
        """Aperture corrections for different photometry algorithms
        (`dict` [`str`, `CellField` | `None`]).  A name that maps to `None`
        has no usable value in any cell.
        """
        return self._aperture_corrections

    @property
    def bounds(self) -> CellGridBounds:
        """The grid of cells that overlap this coadd and a set of missing
        cells (`~tadpl.cells.CellGridBounds`).
        """
        return self._psf.bounds

    @property
    def grid(self) -> CellGrid:
        """The grid of cells that overlap this coadd
        (`~tadpl.cells.CellGrid`).
        """
        return self._psf.bounds.grid

    @property
    def provenance(self) -> CoaddProvenance:
        """Information about the images that went into the coadd
        (`CoaddProvenance` or `None`).
        """
        if self._provenance is None:
            raise AttributeError("Coadd has no provenance information.")
        return self._provenance

    @property
    def backgrounds(self) -> BackgroundMap:
        """A mapping of backgrounds associated with this image
        (`~tadpl.BackgroundMap`).
        """
        return self._backgrounds

    def __getitem__(self, bbox: Box | EllipsisType) -> CellCoadd:
        bbox, _ = self._handle_getitem_args(bbox)
        psf = self.psf[bbox]
        return self._transfer_metadata(
            CellCoadd(
                self.image[bbox],
                mask=self.mask[bbox],
                variance=self.variance[bbox],
                sky_projection=self.sky_projection,
                mask_fractions={k: v[bbox] for k, v in self._mask_fractions.items()},
                noise_realizations=[v[bbox] for v in self._noise_realizations],
                band=self.band,
                psf=psf,
                patch=self._patch,
                provenance=(
                    self._provenance.subset(psf.bounds.cell_indices())
                    if self._provenance is not None
                    else None
                ),
                backgrounds=self._backgrounds,
                aperture_corrections=self._aperture_corrections.copy(),
            ),
            bbox=bbox,
        )

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this cell coadd.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Rendering options; forwarded to all children.
        """
        fields = [
            ReportField(label="skymap", value=self.skymap, role=FieldRole.DERIVED),
            ReportField(label="tract", value=self.tract, role=FieldRole.DERIVED),
            ReportField(label="patch", value=self._patch, role=FieldRole.DERIVED),
            ReportField(label="band", value=self.band, role=FieldRole.DERIVED),
            ReportField(label="bbox", value=self.bbox, repr_value=repr(self.bbox), role=FieldRole.DERIVED),
        ]
        summary = f"CellCoadd({self.bbox!s}, tract={self.tract})"
        if options.brief:
            return Report(type_name="CellCoadd", summary=summary, fields=fields)
        # Components with no report of their own get a line each, so that
        # nothing the coadd carries is absent from its description.
        if self._mask_fractions:
            fields.append(
                ReportField(
                    label="mask_fractions", value=", ".join(self._mask_fractions), role=FieldRole.DERIVED
                )
            )
        if self._noise_realizations:
            n_noise = len(self._noise_realizations)
            fields.append(
                ReportField(
                    label="noise_realizations",
                    value=(
                        f"{n_noise} image{'s' if n_noise != 1 else ''} "
                        f"(dtype {self._noise_realizations[0].array.dtype})"
                    ),
                    role=FieldRole.DERIVED,
                )
            )
        if self._aperture_corrections:
            n_ap_corr = len(self._aperture_corrections)
            # Never print all the keys even in detailed mode since there
            # are usually many of them and they swamp the report.
            ap_corr = f"{n_ap_corr} field{'s' if n_ap_corr != 1 else ''}"
            fields.append(ReportField(label="aperture_corrections", value=ap_corr, role=FieldRole.DERIVED))
        if self._provenance is None:
            # A coadd without provenance is a meaningful state: it is what
            # reading with provenance=False gives, and it is what makes
            # to_legacy_cell_coadd fail.
            fields.append(ReportField(label="provenance", value="none", role=FieldRole.DERIVED))
        child = options.for_child()
        plane = options.for_child("sky_projection", "bbox")
        children: dict[str, Report] = {
            "image": self.image._describe(plane),
            "mask": self.mask._describe(plane),
            "variance": self.variance._describe(plane),
            "sky_projection": self.sky_projection._describe(child, bbox=self.bbox),
            "psf": self.psf._describe(child),
        }
        if self._provenance is not None:
            # The provenance property raises when there is none.  Its cells
            # come from this coadd, so pass them down for the coverage ratio.
            children["provenance"] = self._provenance._describe(child, bounds=self.bounds)
        children["backgrounds"] = self.backgrounds._describe(child)
        return Report(
            type_name="CellCoadd",
            summary=summary,
            fields=fields,
            children=children,
        )

    def copy(self) -> CellCoadd:
        """Deep-copy the coadd."""
        return self._transfer_metadata(
            CellCoadd(
                image=self._image.copy(),
                mask=self._mask.copy(),
                variance=self._variance.copy(),
                sky_projection=self.sky_projection,
                mask_fractions={k: v.copy() for k, v in self._mask_fractions.items()},
                noise_realizations=[v.copy() for v in self._noise_realizations],
                band=self.band,
                psf=self.psf,
                patch=self._patch,
                provenance=self._provenance,
                backgrounds=self._backgrounds.copy(),
                aperture_corrections=self._aperture_corrections.copy(),
            ),
            copy=True,
        )

    def apply_background(self, name: str | None) -> None:
        """Subtract the background with the given name, modifying the image
        in place.

        If ``name`` is `None`, restore the original background.

        Parameters
        ----------
        name
            Name of the background to subtract, or `None` to restore the
            original background.

        Notes
        -----
        If the `image` plane array is a view (``image.array.flags.owndata`` is
        `False`), it is copied before modification along with the background
        map.  This is not symmetric, however: an image that owns its data will
        modify any views (and their background maps) when its background is
        modified.  Read-only images are always copied before being modified.
        """
        adjustment = self._backgrounds._render_adjustment(
            name, bbox=self.bbox, unit=self.unit, dtype=self.image.array.dtype
        )
        if adjustment is not None:
            if not (self._image.array.flags.owndata and self._image.array.flags.writeable):
                self._image = self._image.copy()
                self._backgrounds = self._backgrounds.copy()
            self.image.quantity += adjustment.quantity
        self._backgrounds._subtracted = name

    def serialize(self, archive: OutputArchive[Any]) -> CellCoaddSerializationModel:
        """Serialize the image to an output archive.

        Parameters
        ----------
        archive
            Archive to write to.
        """
        serialized_image = archive.serialize_direct(
            "image",
            functools.partial(self.image.serialize, save_projection=False, tile_shape=self.grid.cell_shape),
        )
        serialized_mask = archive.serialize_direct(
            "mask",
            functools.partial(self.mask.serialize, save_projection=False, tile_shape=self.grid.cell_shape),
        )
        serialized_variance = archive.serialize_direct(
            "variance",
            functools.partial(
                self.variance.serialize, save_projection=False, tile_shape=self.grid.cell_shape
            ),
        )
        serialized_projection = archive.serialize_direct("sky_projection", self.sky_projection.serialize)
        serialized_mask_fractions = {
            k: archive.serialize_direct(
                f"mask_fractions/{k}",
                functools.partial(
                    v.serialize,
                    save_projection=False,
                    tile_shape=self.grid.cell_shape,
                    options_name="mask_fractions",
                ),
            )
            for k, v in self.mask_fractions.items()
        }
        serialized_noise_realizations = [
            archive.serialize_direct(
                f"noise_realizations/{n}",
                functools.partial(
                    v.serialize, save_projection=False, tile_shape=self.grid.cell_shape, options_name="image"
                ),
            )
            for n, v in enumerate(self.noise_realizations)
        ]
        serialized_psf = archive.serialize_direct("psf", self.psf.serialize)
        serialized_aperture_corrections = archive.serialize_direct(
            "aperture_corrections",
            functools.partial(
                CellApertureCorrectionMapSerializationModel.serialize, self.aperture_corrections
            ),
        )
        serialized_provenance = (
            archive.serialize_direct("provenance", self._provenance.serialize)
            if self._provenance is not None
            else None
        )
        serialized_backgrounds = archive.serialize_direct("background", self._backgrounds.serialize)
        return CellCoaddSerializationModel(
            image=serialized_image,
            mask=serialized_mask,
            variance=serialized_variance,
            sky_projection=serialized_projection,
            mask_fractions=serialized_mask_fractions,
            noise_realizations=serialized_noise_realizations,
            band=self._band,
            psf=serialized_psf,
            aperture_corrections=serialized_aperture_corrections,
            patch=self._patch,
            provenance=serialized_provenance,
            backgrounds=serialized_backgrounds,
            metadata=self._metadata,
        )

    @staticmethod
    def _get_archive_tree_type[P: pydantic.BaseModel](
        pointer_type: type[P],
    ) -> type[CellCoaddSerializationModel[P]]:
        """Return the serialization model type for this object for an archive
        type that uses the given pointer type.
        """
        return CellCoaddSerializationModel[pointer_type]  # type: ignore

    @staticmethod
    def from_legacy_cell_coadd(
        legacy: LegacyMultipleCellCoadd,
        *,
        plane_map: Mapping[str, MaskPlane] | None = None,
        tract_info: TractInfo,
        bbox: Box | None = None,
    ) -> CellCoadd:
        """Convert from a `lsst.cell_coadds.MultipleCellCoadd` instance.

        Parameters
        ----------
        legacy
            A `lsst.cell_coadds.MultipleCellCoadd` instance to convert.
        plane_map
            A mapping from legacy mask plane name to the new plane name and
            description.
        tract_info
            Information about the full tract.
        bbox
            Bounding box of the image.  The default is to include just the
            bounding box of the valid cells, which may not cover a full patch.
        """
        from lsst.geom import Box2I

        if plane_map is None:
            plane_map = get_legacy_deep_coadd_mask_planes()
        if bbox is None:
            legacy_bbox = Box2I()
            for single_cell in legacy.cells.values():
                legacy_bbox.include(single_cell.inner.bbox)
        else:
            legacy_bbox = box_to_legacy(bbox)
        legacy_stitched = legacy.stitch(legacy_bbox)
        unit = astropy.units.Unit(legacy.units.value)
        tract_bbox = box_from_legacy(tract_info.getBBox())
        sky_projection = sky_projection_from_legacy(
            legacy.wcs,
            TractFrame(
                skymap=legacy.identifiers.skymap,
                tract=legacy.identifiers.tract,
                bbox=tract_bbox,
            ),
            pixel_bounds=tract_bbox,
        )
        band = legacy.identifiers.band
        image = image_from_legacy(legacy_stitched.image, unit=unit)
        mask = mask_from_legacy(legacy_stitched.mask, plane_map=plane_map)
        variance = image_from_legacy(legacy_stitched.variance, unit=unit**2)
        noise_realizations = [
            image_from_legacy(noise_image) for noise_image in legacy_stitched.noise_realizations
        ]
        mask_fractions = (
            {"rejected": image_from_legacy(legacy_stitched.mask_fractions)}
            if legacy_stitched.mask_fractions is not None
            else {}
        )
        psf = CellPointSpreadFunction.from_legacy(legacy_stitched.psf, image.bbox)
        aperture_corrections = {
            ap_corr_name: CellField.from_legacy_aperture_correction(legacy_ap_corr, psf.bounds)
            for ap_corr_name, legacy_ap_corr in legacy_stitched.ap_corr_map.items()
        }
        patch_info = tract_info[legacy.identifiers.patch]
        patch = PatchDefinition(
            id=patch_info.getSequentialIndex(),
            index=YX(y=legacy.identifiers.patch.y, x=legacy.identifiers.patch.x),
            inner_bbox=box_from_legacy(patch_info.getInnerBBox()),
            cells=cell_grid_from_legacy(legacy.grid),
        )
        provenance = CoaddProvenance.from_legacy(legacy)
        return CellCoadd(
            image=image,
            mask=mask,
            variance=variance,
            mask_fractions=mask_fractions,
            noise_realizations=noise_realizations,
            sky_projection=sky_projection,
            band=band,
            psf=psf,
            aperture_corrections=aperture_corrections,
            patch=patch,
            provenance=provenance,
        )

    def to_legacy_cell_coadd(
        self, copy: bool | None = None, plane_map: Mapping[str, MaskPlane] | None = None
    ) -> LegacyMultipleCellCoadd:
        """Convert to a `lsst.cell_coadds.MultipleCellCoadd` instance.

        Parameters
        ----------
        copy
            If `True`, always copy the image and variance pixel data.
            If `False`, return a view, and raise `TypeError` if the pixel data
            is read-only (this is not supported by afw).  If `None`, only copy
            if the pixel data is read-only.  Mask pixel data is always copied.
        plane_map
            A mapping from legacy mask plane name to the new plane name and
            description.
        """
        from frozendict import frozendict

        from lsst.cell_coadds import CellIdentifiers as LegacyCellIdentifiers
        from lsst.cell_coadds import CoaddUnits as LegacyCoaddUnits
        from lsst.cell_coadds import CommonComponents as LegacyCommonComponents
        from lsst.cell_coadds import MultipleCellCoadd as LegacyMultipleCellCoadd
        from lsst.cell_coadds import OwnedImagePlanes as LegacyOwnedImagePlanes
        from lsst.cell_coadds import PatchIdentifiers as LegacyPatchIdentifiers
        from lsst.cell_coadds import SingleCellCoadd as LegacySingleCellCoadd
        from lsst.skymap import Index2D as LegacyIndex2D

        if plane_map is None:
            plane_map = get_legacy_deep_coadd_mask_planes()
        if self.unit != astropy.units.nJy:
            raise ValueError("CellCoadd.to_legacy requires nJy pixel units.")
        legacy_grid = cell_grid_to_legacy(self.grid)
        visit_polygons = self.provenance.to_legacy_polygon_map()
        legacy_common = LegacyCommonComponents(
            units=LegacyCoaddUnits.nJy,
            wcs=sky_projection_to_legacy(self.sky_projection),
            band=self.band,
            identifiers=LegacyPatchIdentifiers(
                self.skymap,
                self.tract,
                LegacyIndex2D(x=self.patch.index.x, y=self.patch.index.y),
                band=self.band,
            ),
            visit_polygons=visit_polygons,
        )
        legacy_inputs = self.provenance.to_legacy_cell_coadd_inputs(visit_polygons.keys())
        cells: list[LegacySingleCellCoadd] = []
        for cell_index in self.bounds.cell_indices():
            cell_bbox = self.grid.bbox_of(cell_index)
            if not self.bbox.contains(cell_bbox):
                raise ValueError(
                    f"MultipleCellCoadd requires full cells; cell {cell_index} "
                    f"with bbox {cell_bbox} is not within {self.bbox}."
                )
            # Legacy type only has room for one mask_fractions plane.
            legacy_mask_fractions = (
                image_to_legacy(next(iter(self.mask_fractions.values()))[cell_bbox], copy=copy)
                if self.mask_fractions
                else None
            )
            legacy_planes = LegacyOwnedImagePlanes(
                image=image_to_legacy(self.image[cell_bbox], copy=copy),
                mask=mask_to_legacy(self.mask[cell_bbox], plane_map),
                variance=image_to_legacy(self.variance[cell_bbox], copy=copy),
                mask_fractions=legacy_mask_fractions,
                noise_realizations=[
                    image_to_legacy(n[cell_bbox], copy=copy) for n in self.noise_realizations
                ],
            )
            legacy_aperture_correction_map = frozendict(
                {
                    name: field.value_in_cell(cell_index)
                    if field is not None and cell_index not in field.bounds.missing
                    else np.nan
                    for name, field in self.aperture_corrections.items()
                }
            )
            cells.append(
                LegacySingleCellCoadd(
                    legacy_planes,
                    psf=image_to_legacy(self.psf[cell_index], copy=copy),
                    inner_bbox=box_to_legacy(cell_bbox),
                    common=legacy_common,
                    inputs=legacy_inputs[cell_ij_to_legacy(cell_index)],
                    identifiers=LegacyCellIdentifiers(
                        self.skymap,
                        self.tract,
                        legacy_common.identifiers.patch,
                        band=self.band,
                        cell=cell_ij_to_legacy(cell_index),
                    ),
                    aperture_correction_map=legacy_aperture_correction_map,
                )
            )
        return LegacyMultipleCellCoadd(
            cells,
            legacy_grid,
            outer_cell_size=to_legacy_int_extent(self.grid.cell_shape),
            psf_image_size=to_legacy_int_extent(self.psf.kernel_bbox.shape),
            common=legacy_common,
            inner_bbox=box_to_legacy(self.bbox),
        )

    @staticmethod
    def from_legacy_lazy_coadd(
        legacy: LegacyExposure,
        *,
        instrument: str,
        plane_map: Mapping[str, MaskPlane] | None = None,
        tract_info: TractInfo,
        skymap: str | None = None,
        patch: int | None = None,
        band: str | None = None,
    ) -> CellCoadd:
        """Convert from a `lsst.afw.image.Exposure` instance with a lazy
        PSF and/or aperture corrections.

        This approximates the given image's PSF and aperture corrections by
        evaluating them at cell centers and assuming they are valid for the
        entirety of the cell.

        Parameters
        ----------
        legacy
            A `lsst.afw.image.Exposure` instance to convert.
        instrument
            Name of the instrument that produced all inputs to this coadd.
        plane_map
            A mapping from legacy mask plane name to the new plane name and
            description.
        tract_info
            Information about the full tract.
        skymap
            Name of the skymap.
        patch
            ID of the patch this coadd belongs to.
        band
            Name of the bandpass filter.
        """
        if plane_map is None:
            plane_map = get_legacy_non_cell_coadd_mask_planes()
        legacy_md = legacy.getMetadata()
        if skymap is None:
            skymap = legacy_md.get("LSST BUTLER DATAID SKYMAP")
            if skymap is None:
                raise ValueError("No skymap name provided and no skymap name found in header.")
        if patch is None:
            patch = legacy_md.get("LSST BUTLER DATAID PATCH")
            if patch is None:
                raise ValueError("No patch ID provided and no patch ID found in header.")
        if band is None:
            band = legacy_md.get("LSST BUTLER DATAID BAND")
            if band is None:
                raise ValueError("No band name provided and no band name found in header.")
        tract_bbox = box_from_legacy(tract_info.getBBox())
        sky_projection = sky_projection_from_legacy(
            legacy.wcs,
            TractFrame(
                skymap=skymap,
                tract=tract_info.getId(),
                bbox=tract_bbox,
            ),
            pixel_bounds=tract_bbox,
        )
        image = image_from_legacy(legacy.image, unit=astropy.units.nJy)
        if (legacy_photo_calib := legacy.getPhotoCalib()) is not None and (
            field_from_legacy_photo_calib(legacy_photo_calib, image.bbox) is not None
        ):
            raise ValueError(
                "Legacy coadd pixels must already be calibrated to nJy (an identity PhotoCalib)."
            )
        mask = mask_from_legacy(legacy.mask, plane_map=plane_map)
        variance = image_from_legacy(legacy.variance, unit=astropy.units.nJy**2)
        patch_definition = PatchDefinition.from_legacy_patch_info(tract_info[patch])
        psf_bounds = CellGridBounds(grid=patch_definition.cells, bbox=patch_definition.cells.bbox)[
            box_from_legacy(legacy.getBBox())
        ]
        psf = CellPointSpreadFunction.approximate_from_legacy(legacy.psf, psf_bounds)
        aperture_corrections = approximate_aperture_corrections_from_legacy(
            legacy.info.getApCorrMap(), psf.bounds
        )
        provenance = CoaddProvenance.from_legacy_lazy(
            legacy.info.getCoaddInputs(),
            bounds=psf.bounds,
            sky_projection=sky_projection,
            instrument=instrument,
        )
        return CellCoadd(
            image=image,
            mask=mask,
            variance=variance,
            mask_fractions={},
            noise_realizations=[],
            sky_projection=sky_projection,
            band=band,
            psf=psf,
            aperture_corrections=aperture_corrections,
            patch=patch_definition,
            provenance=provenance,
        )

    def to_legacy(
        self, copy: bool | None = None, plane_map: Mapping[str, MaskPlane] | None = None
    ) -> LegacyExposure:
        """Convert to a `lsst.afw.image.Exposure` instance.

        Parameters
        ----------
        copy
            If `True`, always copy the image and variance pixel data.
            If `False`, return a view, and raise `TypeError` if the pixel data
            is read-only (this is not supported by afw).  If `None`, only copy
            if the pixel data is read-only.  Mask pixel data is always copied.
        plane_map
            A mapping from legacy mask plane name to the new plane name and
            description.

        Returns
        -------
        `lsst.afw.image.Exposure`
            A legacy representation of the coadd.  This will have its ``wcs``,
            ``psf``, ``filter``, ``photoCalib``, and ``metadata`` components
            set.  The ``apCorrMap`` component is not set, because there is no
            true `lsst.afw.math.BoundedField` representation for cell-coadd
            aperture corrections, and the ``coaddInputs`` component is not set
            because that data structure cannot fully capture cell-coadd
            provenance.

        Notes
        -----
        This method requires the `provenance` attribute to have been populated
        at construction.
        """
        from lsst.afw.image import Exposure as LegacyExposure
        from lsst.afw.image import FilterLabel as LegacyFilterLabel

        if plane_map is None:
            plane_map = get_legacy_deep_coadd_mask_planes()
        legacy_masked_image = masked_image_to_legacy(self, copy=copy, plane_map=plane_map)
        result = LegacyExposure(legacy_masked_image, dtype=self.image.array.dtype)
        result_info = result.info
        result_info.setWcs(sky_projection_to_legacy(self.sky_projection))
        result_info.setPsf(self.psf.to_legacy())
        result_info.setFilter(LegacyFilterLabel.fromBand(self.band))
        result_info.setPhotoCalib(make_legacy_photo_calib(self.unit))
        # We don't do setCoaddInputs because that data structure can't really
        # represent cell-coadd provenance accurately, and it's not clear
        # anything would use it.
        fill_legacy_metadata(self, result_info.getMetadata())
        # We can't do setApCorrMap because the legacy
        # StitchedApertureCorrection is not a real C++ BoundedField, just a
        # Python duck-alike.
        return result


class CellCoaddSerializationModel[P: pydantic.BaseModel](MaskedImageSerializationModel[P]):
    """A Pydantic model used to represent a serialized `CellCoadd`."""

    SCHEMA_NAME: ClassVar[str] = "cell_coadd"
    SCHEMA_URL_BASE: ClassVar[str] = "https://images.lsst.io/schemas"
    SCHEMA_VERSION: ClassVar[str] = "1.0.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    PUBLIC_TYPE: ClassVar[type] = CellCoadd

    # Inherited attributes are duplicated because that improves the docs
    # (some limitation in the sphinx/pydantic integration), and these are
    # important docs.

    image: ImageSerializationModel[P] = pydantic.Field(description="The main data image.")
    mask: MaskSerializationModel[P] = pydantic.Field(
        description="Bitmask that annotates the main image's pixels."
    )
    variance: ImageSerializationModel[P] = pydantic.Field(
        description="Per-pixel variance estimates for the main image."
    )
    sky_projection: SkyProjectionSerializationModel[P] = pydantic.Field(
        description="Projection that maps the pixel grid to the sky.",
    )
    mask_fractions: dict[str, ImageSerializationModel[P]] = pydantic.Field(
        description=(
            "A mapping from an input-image mask plane name to an image of the weights sums of that plane."
        )
    )
    noise_realizations: list[ImageSerializationModel[P]] = pydantic.Field(
        description=(
            "A mapping from an input-image mask plane name to an image of the weights sums of that plane."
        )
    )
    band: str | None = pydantic.Field(description="Name of the band.")
    psf: CellPointSpreadFunctionSerializationModel = pydantic.Field(
        description="Effective point-spread function model for the coadd."
    )
    aperture_corrections: CellApertureCorrectionMapSerializationModel | None = pydantic.Field(
        None, description="Coadded aperture corrections for different photometry algorithms."
    )
    patch: PatchDefinition | None = pydantic.Field(description="Identifiers and geometry for the patch.")
    provenance: CoaddProvenanceSerializationModel | None = pydantic.Field(
        description="Information about the images that went into the coadd."
    )
    backgrounds: BackgroundMapSerializationModel = pydantic.Field(
        default_factory=BackgroundMapSerializationModel,
        description="Background models associated with this image.",
    )

    def deserialize(
        self,
        archive: InputArchive[Any],
        *,
        bbox: Box | None = None,
        provenance: bool = True,
        **kwargs: Any,
    ) -> CellCoadd:
        """Deserialize an image from an input archive.

        Parameters
        ----------
        archive
            Archive to read from.
        bbox
            Bounding box of a subimage to read instead.
        provenance
            Whether to read and attach provenance information.
        **kwargs
            Unsupported keyword arguments are accepted only to provide better
            error messages (raising
            `~tadpl.serialization.InvalidParameterError`).
        """
        if kwargs:
            raise InvalidParameterError(f"Unrecognized parameters for CellCoadd: {set(kwargs.keys())}.")
        # The mask fractions, noise realizations and PSF are arrays of their
        # own, so an archive opened for multithreaded reading can read them at
        # the same time as the image, mask and variance.
        reads: dict[
            tuple[str | int, ...], tuple[list[ArrayReferenceModel | InlineArrayModel], Callable[[], Any]]
        ] = {}
        for name, image_model in self.mask_fractions.items():
            reads["mask_fractions", name] = (
                [image_model.array_model],
                functools.partial(image_model.deserialize, archive, bbox=bbox),
            )
        for n, image_model in enumerate(self.noise_realizations):
            reads["noise_realizations", n] = (
                [image_model.array_model],
                functools.partial(image_model.deserialize, archive, bbox=bbox),
            )
        reads[("psf",)] = ([self.psf.array], functools.partial(self.psf.deserialize, archive, bbox=bbox))
        masked_image, results = self._deserialize_planes(archive, bbox=bbox, extra=reads)
        mask_fractions = {
            name.removeprefix("mask_fractions/"): results["mask_fractions", name]
            for name in self.mask_fractions
        }
        noise_realizations = [results["noise_realizations", n] for n in range(len(self.noise_realizations))]
        psf = results[("psf",)]
        sky_projection = self.sky_projection.deserialize(archive)
        aperture_corrections = (
            self.aperture_corrections.deserialize(archive) if self.aperture_corrections is not None else {}
        )
        coadd_provenance: CoaddProvenance | None = None
        if self.provenance is not None and provenance:
            coadd_provenance = self.provenance.deserialize(archive)
            if bbox is not None:
                coadd_provenance = coadd_provenance.subset(psf.bounds.cell_indices())
        backgrounds = self.backgrounds.deserialize(archive)
        return CellCoadd(
            masked_image.image,
            mask=masked_image.mask,
            variance=masked_image.variance,
            mask_fractions=mask_fractions,
            noise_realizations=noise_realizations,
            sky_projection=sky_projection,
            band=self.band,
            psf=psf,
            aperture_corrections=aperture_corrections,
            patch=self.patch,
            provenance=coadd_provenance,
            backgrounds=backgrounds,
        )._finish_deserialize(self)

    def deserialize_component(self, component: str, archive: InputArchive[Any], **kwargs: Any) -> Any:
        match component:
            case "mask_fractions":
                return {
                    name: image_model.deserialize(archive, **kwargs)
                    for name, image_model in self.mask_fractions.items()
                }
            case "noise_realizations":
                return [image_model.deserialize(archive, **kwargs) for image_model in self.noise_realizations]
            case "aperture_corrections" if self.aperture_corrections is None:
                # super() delegation handles the not-None case.
                return {}
            case "masked_image":
                return super().deserialize(archive, **kwargs)
        return super().deserialize_component(component, archive, **kwargs)
