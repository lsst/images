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

__all__ = ("VisitImage", "VisitImageSerializationModel")

import functools
import logging
from collections.abc import Mapping
from types import EllipsisType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import astropy.io.fits
import astropy.units
import numpy as np
import pydantic
from astro_metadata_translator import ObservationInfo
from tadpl import (
    BackgroundMap,
    BackgroundMapSerializationModel,
    Bounds,
    Box,
    DetectorFrame,
    Image,
    ImageSerializationModel,
    Mask,
    MaskedImage,
    MaskedImageSerializationModel,
    MaskPlane,
    MaskSchema,
    MaskSerializationModel,
    Polygon,
    SkyProjection,
    SkyProjectionAstropyView,
    SkyProjectionSerializationModel,
    get_legacy_visit_image_mask_planes,
)
from tadpl._concrete_bounds import BoundsSerializationModel
from tadpl.describe import DescribeOptions, FieldRole, Report, ReportField
from tadpl.fields import (
    BaseField,
    Field,
    FieldSerializationModel,
    compute_unit_conversion_scaling,
    field_from_legacy_photo_calib,
)
from tadpl.fits import FitsOpaqueMetadata, parse_legacy_bunit
from tadpl.psfs import (
    GaussianPointSpreadFunction,
    GaussianPSFSerializationModel,
    PiffSerializationModel,
    PiffWrapper,
    PointSpreadFunction,
)
from tadpl.serialization import (
    ArchiveReadError,
    InputArchive,
    InvalidParameterError,
    MetadataValue,
    OutputArchive,
)
from tadpl.utils import is_none

from ._obs_info_from_legacy import obs_info_from_legacy
from ._observation_summary_stats import ObservationSummaryStats
from .aperture_corrections import (
    ApertureCorrectionMap,
    ApertureCorrectionMapSerializationModel,
    aperture_corrections_from_legacy,
    aperture_corrections_to_legacy,
)
from .cameras import Detector, DetectorSerializationModel
from .psfs._legacy import LegacyPointSpreadFunction, PSFExSerializationModel, PSFExWrapper

if TYPE_CHECKING:
    try:
        from lsst.afw.cameraGeom import Detector as LegacyDetector
        from lsst.afw.image import Exposure as LegacyExposure
        from lsst.afw.image import FilterLabel as LegacyFilterLabel
        from lsst.afw.image import VisitInfo as LegacyVisitInfo
        from lsst.daf.butler import DimensionRecord
    except ImportError:
        type LegacyDetector = Any  # type: ignore[no-redef]
        type LegacyExposure = Any  # type: ignore[no-redef]
        type LegacyFilterLabel = Any  # type: ignore[no-redef]
        type LegacyVisitInfo = Any  # type: ignore[no-redef]
        type DimensionRecord = Any  # type: ignore[no-redef]

_LOG = logging.getLogger("lsst.images")


class VisitImage(MaskedImage):
    """A calibrated single-visit image.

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
    mask_schema
        Schema for the mask plane.  Must be provided if and only if ``mask`` is
        not provided.
    sky_projection
        Projection that maps the pixel grid to the sky.  Can only be `None` if
        a ``sky_projection`` is already attached to ``image``.
    bounds
        The region where this image's pixels and other properties are valid.
        If not provided, the bounding box of the image is used.  Other
        components (``psf``, ``sky_projection``, ``aperture_corrections``,
        etc.) are assumed to have their own bounds which may or may not be the
        same as the image bounds.  If ``bounds`` extends beyond the image
        bounding box, the intersection between ``bounds`` and the image
        bounding box is used instead.
    obs_info
        General information about this visit in standardized form.
    summary_stats
        Summary statistics associated with this visit.  Initialized to default
        values if not provided.
    photometric_scaling
        Field that can be used to multiply a post-ISR image units to yield
        calibrated image units.  This may be a scaling that was already
        applied (so dividing by it will recover the post-ISR units) or a
        scaling that has not been applied, depending on ``image.unit``.
    psf
        Point-spread function model for this image, or an exception explaining
        why it could not be read (to be raised if the PSF is requested later).
    detector
        Geometry and electronic information for the detector attached to this
        image.
    aperture_corrections : `dict` [`str`, `~tadpl.fields.BaseField`]
        Mapping from photometry algorithm name to the aperture correction for
        that algorithm.
    backgrounds
        Background models associated with this image.
    band
        Name of the passband the image was observed with (this is a shorter,
        less specific version of ``obs_info.physical_filter``).
    metadata
        Arbitrary flexible metadata to associate with the image.
    """

    def __init__(
        self,
        image: Image,
        *,
        mask: Mask | None = None,
        variance: Image | None = None,
        mask_schema: MaskSchema | None = None,
        sky_projection: SkyProjection[DetectorFrame] | None = None,
        bounds: Bounds | None = None,
        obs_info: ObservationInfo | None = None,
        summary_stats: ObservationSummaryStats | None = None,
        photometric_scaling: Field | None = None,
        psf: PointSpreadFunction | ArchiveReadError,
        detector: Detector,
        aperture_corrections: ApertureCorrectionMap | None = None,
        backgrounds: BackgroundMap | None = None,
        band: str,
        metadata: dict[str, MetadataValue] | None = None,
    ) -> None:
        super().__init__(
            image,
            mask=mask,
            variance=variance,
            mask_schema=mask_schema,
            sky_projection=sky_projection,
            metadata=metadata,
        )
        if self.image.unit is None:
            raise TypeError("The image component of a VisitImage must have units.")
        if self.image.sky_projection is None:
            raise TypeError("The sky_projection component of a VisitImage cannot be None.")
        if obs_info is None:
            raise TypeError("The observation info component of a VisitImage cannot be None.")
        if obs_info.physical_filter is None:
            raise ValueError("The obs_info.physical_filter attribute of a VisitImage cannot be None.")
        self._obs_info = obs_info
        if not isinstance(self.image.sky_projection.pixel_frame, DetectorFrame):
            raise TypeError("The sky_projection's pixel frame must be a DetectorFrame for VisitImage.")
        if summary_stats is None:
            summary_stats = ObservationSummaryStats()
        self._summary_stats = summary_stats
        if photometric_scaling is not None and photometric_scaling.unit is None:
            raise TypeError("If a photometric_scaling is provided, it must have units.")
        self._photometric_scaling = photometric_scaling
        self._psf = psf
        self._detector = detector
        self._aperture_corrections = aperture_corrections if aperture_corrections is not None else {}
        self._bounds = bounds if bounds is not None else self.bbox
        if not self.bbox.contains(self._bounds.bbox):
            self._bounds = self._bounds.intersection(self.bbox)
        self._backgrounds = backgrounds if backgrounds is not None else BackgroundMap()
        self._band = band

    @property
    def unit(self) -> astropy.units.UnitBase:
        """The units of the image plane (`astropy.units.Unit`)."""
        return cast(astropy.units.UnitBase, super().unit)

    @property
    def sky_projection(self) -> SkyProjection[DetectorFrame]:
        """The projection that maps the pixel grid to the sky
        (`~tadpl.SkyProjection` [`~tadpl.DetectorFrame`]).
        """
        return cast(SkyProjection[DetectorFrame], super().sky_projection)

    @property
    def bounds(self) -> Bounds:
        """The region where pixels are valid (`~tadpl.Bounds`)."""
        return self._bounds

    @property
    def obs_info(self) -> ObservationInfo:
        """General information about this observation in standard form.
        (`~astro_metadata_translator.ObservationInfo`).
        """
        return self._obs_info

    @property
    def physical_filter(self) -> str:
        """Full name of the physical bandpass filter (`str`)."""
        assert self._obs_info.physical_filter is not None, "Guaranteed at construction."
        return self._obs_info.physical_filter

    @property
    def band(self) -> str:
        """Short name of the bandpass filter (`str`)."""
        return self._band

    @property
    def astropy_wcs(self) -> SkyProjectionAstropyView:
        """An Astropy WCS for the pixel arrays
        (`~tadpl.SkyProjectionAstropyView`).

        Notes
        -----
        As expected for Astropy WCS objects, this defines pixel coordinates
        such that the first row and column in the arrays are ``(0, 0)``, not
        ``bbox.start``, as is the case for `sky_projection`.

        This object satisfies the `astropy.wcs.wcsapi.BaseHighLevelWCS` and
        `astropy.wcs.wcsapi.BaseLowLevelWCS` interfaces, but it is not an
        `astropy.wcs.WCS` (use `fits_wcs` for that).
        """
        return cast(SkyProjectionAstropyView, super().astropy_wcs)

    @property
    def summary_stats(self) -> ObservationSummaryStats:
        """Optional summary statistics for this observation
        (`ObservationSummaryStats`).
        """
        return self._summary_stats

    @property
    def photometric_scaling(self) -> Field | None:
        """Field that multiplies a post-ISR image to yield the calibrated
        image (~`~tadpl.fields.BaseField`).
        """
        return self._photometric_scaling

    @photometric_scaling.setter
    def photometric_scaling(self, value: Field) -> None:
        if value.unit is None:
            raise TypeError("The photometric_scaling for a VisitImage must have units.")
        self._photometric_scaling = value

    @property
    def psf(self) -> PointSpreadFunction:
        """The point-spread function model for this image
        (`~tadpl.psfs.PointSpreadFunction`).
        """
        if isinstance(self._psf, ArchiveReadError):
            raise self._psf
        return self._psf

    @psf.setter
    def psf(self, value: PointSpreadFunction) -> None:
        self._psf = value

    @property
    def detector(self) -> Detector:
        """Geometry and electronic information about the detector
        (`.cameras.Detector`).
        """
        return self._detector

    @property
    def aperture_corrections(self) -> ApertureCorrectionMap:
        """A mapping from photometry algorithm name to the aperture correction
        field for that algorithm (`dict` [`str`, `~tadpl.fields.BaseField`]).
        """
        return self._aperture_corrections

    @property
    def backgrounds(self) -> BackgroundMap:
        """A mapping of backgrounds associated with this image
        (`~tadpl.BackgroundMap`).
        """
        return self._backgrounds

    def __getitem__(self, bbox: Box | EllipsisType) -> VisitImage:
        bbox, _ = self._handle_getitem_args(bbox)
        return self._transfer_metadata(
            VisitImage(
                self.image[bbox],
                mask=self.mask[bbox],
                variance=self.variance[bbox],
                sky_projection=self.sky_projection,
                psf=self._psf,
                obs_info=self.obs_info,
                bounds=self._bounds,  # don't need to intersect here, because __init__ will do that.
                summary_stats=self.summary_stats,
                detector=self._detector,
                photometric_scaling=self._photometric_scaling,
                aperture_corrections=self.aperture_corrections,
                backgrounds=self._backgrounds,
                band=self._band,
            ),
            bbox=bbox,
        )

    def _summary_stats_describe_options(self, options: DescribeOptions) -> DescribeOptions:
        """Return the options the summary-statistics child report is built
        with.

        Parameters
        ----------
        options : `DescribeOptions`
            Options this image's own report is being built with.

        Returns
        -------
        options : `DescribeOptions`
            Options for the child report.

        Notes
        -----
        `ObservationSummaryStats.raCorners` and
        `~ObservationSummaryStats.decCorners` hold the sky corners of the
        image the statistics were measured on, which the sky projection
        tabulates more readably.  Taking a cutout does not recompute the
        statistics, so those corners still describe the original image and
        are worth keeping wherever they no longer match the pixels on hand.
        """
        if self.bbox == self.detector.bbox:
            return options.for_child("corners")
        return options.for_child()

    def _describe_psf(self, options: DescribeOptions) -> Report:
        """Return the report for this image's PSF, or for the error that
        stopped it being read.

        Parameters
        ----------
        options : `DescribeOptions`
            Options the child report is built with.

        Returns
        -------
        report : `Report`
            Report describing the PSF, or naming it unreadable.

        Notes
        -----
        A PSF that could not be read is a supported state of a visit image,
        not a failure of it, and it is often the only unreadable part: a PSF
        model can depend on a package the reader does not have installed.
        Describing it therefore has to say what is missing and why, rather
        than raise and take the report of everything else with it.
        """
        if isinstance(self._psf, ArchiveReadError):
            return Report(
                type_name="PointSpreadFunction",
                summary=f"unreadable ({self._psf})",
                inline=True,
            )
        return self._psf._describe(options)

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this visit image.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Rendering options; forwarded to all children.  Child construction
            can be expensive, so `DescribeOptions.brief` skips it.
        """
        # The image and mask schema are rendered as children below, and the
        # image renders as ``Image(bbox, dtype)``, which would restate the
        # shared bbox.  Both are REPR_ONLY so only repr sees them.
        fields = [
            ReportField(
                label="image",
                value=self.image,
                repr_value=repr(self.image),
                positional=True,
                role=FieldRole.REPR_ONLY,
            ),
            ReportField(
                label="mask_schema",
                value=self.mask.schema,
                repr_value=repr(self.mask.schema),
                role=FieldRole.REPR_ONLY,
            ),
            ReportField(label="band", value=self.band, role=FieldRole.DERIVED),
            ReportField(label="physical_filter", value=self.physical_filter, role=FieldRole.DERIVED),
            ReportField(label="bbox", value=self.bbox, repr_value=repr(self.bbox), role=FieldRole.DERIVED),
        ]
        summary = f"VisitImage({self.image!s}, {list(self.mask.schema.names)})"
        if options.brief:
            return Report(type_name="VisitImage", summary=summary, fields=fields)
        child = options.for_child()
        plane = options.for_child("sky_projection", "bbox")
        children: dict[str, Report] = {
            "image": self.image._describe(plane),
            "mask": self.mask._describe(plane),
            "variance": self.variance._describe(plane),
            "sky_projection": self.sky_projection._describe(child, bbox=self.bbox),
            "psf": self._describe_psf(child),
            "detector": self.detector._describe(child),
            "summary_stats": self.summary_stats._describe(self._summary_stats_describe_options(options)),
            "backgrounds": self.backgrounds._describe(child),
        }
        if self.photometric_scaling is not None:
            children["photometric_scaling"] = self.photometric_scaling._describe(child)
        return Report(
            type_name="VisitImage",
            summary=summary,
            fields=fields,
            children=children,
        )

    def copy(self, *, copy_detector: bool = False) -> VisitImage:
        """Deep-copy the visit image.

        Parameters
        ----------
        copy_detector
            Whether to deep-copy the `detector` attribute.
        """
        return self._transfer_metadata(
            VisitImage(
                image=self._image.copy(),
                mask=self._mask.copy(),
                variance=self._variance.copy(),
                psf=self._psf,
                obs_info=self.obs_info,
                bounds=self._bounds,
                summary_stats=self.summary_stats.model_copy(),
                detector=self._detector.copy() if copy_detector else self._detector,
                photometric_scaling=self._photometric_scaling,
                aperture_corrections=self.aperture_corrections.copy(),
                backgrounds=self._backgrounds.copy(),
                band=self.band,
            ),
            copy=True,
        )

    def convert_unit(
        self,
        unit: astropy.units.UnitBase = astropy.units.nJy,
        copy: Literal["as-needed"] | bool = True,
        copy_detector: bool = False,
    ) -> VisitImage:
        """Return an equivalent image with different pixel units.

        Parameters
        ----------
        unit
            The unit to transform to.  This may be any of the following:

            - any unit directly relatable to the current units via Astropy;
            - any unit relatable to the product of the current units with the
              `photometric_scaling` (i.e. if the current image is in
              instrumental units but we know how to calibrate them)
            - any unit relatable to the quotient of the current units with the
              `photometric_scaling` (i.e. if the current image is in
              calibrated units and we want to revert back to instrumental
              units).
        copy
            Whether to copy the images and other components.  If `True`, all
            components that aren't controlled by some other argument will
            always be deep-copied.  If `False`, the operation will fail if the
            image is not already in the right units.  If ``as-needed``, only
            the image and variance will be copied, and only if they are not
            already in the right units.
        copy_detector
            Whether to deep-copy the `detector` attribute.

        Returns
        -------
        `VisitImage`
            An image with the given units.
        """
        if copy not in (True, False, "as-needed"):
            raise TypeError(f"Invalid value for 'copy' parameter: {copy!r}.")
        match compute_unit_conversion_scaling(
            self.unit, unit, self.photometric_scaling, bbox=self.bbox, dtype=self.image.array.dtype
        ):
            case None:
                if copy is True:  # not "as-needed"
                    return self.copy()
                else:
                    return self[...]
            case float() as factor:
                if copy is False:
                    raise astropy.units.UnitConversionError(
                        f"Units must be converted ({self.unit} -> {unit}), but copy=False."
                    )
                image = Image(
                    self._image.array * factor, bbox=self.bbox, sky_projection=self.sky_projection, unit=unit
                )
                variance = Image(
                    self._variance.array * factor**2,
                    bbox=self.bbox,
                    unit=unit**2,
                )
            case np.ndarray() as scaling_array:
                if copy is False:
                    raise astropy.units.UnitConversionError(
                        f"Photometric scaling must be applied to go from ={self.unit} to {unit}, "
                        "but copy=False."
                    )
                # We needed to allocate a new array to evaluate the scaling
                # field, and then we need to allocate another to hold its
                # square for the variance scaling. But then we can multiply
                # those arrays in-place to get the output image and variance to
                # avoid yet more allocations (note we can't instead multiply
                # the visit image's image and variance arrays in place because
                # they might have other references that are still associated
                # with the old units).
                image = Image(scaling_array, bbox=self.bbox, unit=unit)
                variance = Image(np.square(scaling_array), bbox=self.bbox, unit=unit**2)
                image.array *= self._image.array
                variance.array *= self._variance.array
        copy_components = copy is True
        return self._transfer_metadata(
            VisitImage(
                image=image,
                mask=self._mask if not copy_components else self._mask.copy(),
                variance=variance,
                sky_projection=self.sky_projection,  # never copied; immutable
                obs_info=self.obs_info if not copy_components else self.obs_info.model_copy(),
                psf=self._psf,  # never copied; immutable
                bounds=self._bounds,  # never copied; immutable
                summary_stats=self.summary_stats if not copy_components else self.summary_stats.model_copy(),
                detector=self._detector if not copy_detector else self._detector.copy(),
                photometric_scaling=self._photometric_scaling,  # never copied; immutable
                aperture_corrections=(
                    self.aperture_corrections if not copy_components else self.aperture_corrections.copy()
                ),
                # Both branches above allocate fresh image/variance arrays, so
                # copy the background map to keep its ownership aligned.
                backgrounds=self.backgrounds.copy(),
                band=self.band,
            )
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
        This handles background models that are either in the same units as
        the image or in units accessible via `photometric_scaling` (by scaling
        the background automatically).

        If the `image` plane array is a view (``image.array.flags.owndata`` is
        `False`), it is copied before modification along with the background
        map.  This is not symmetric, however: an image that owns its data will
        modify any views (and their background maps) when its background is
        modified.  Read-only images are always copied before being modified.
        """
        adjustment = self._backgrounds._render_adjustment(
            name,
            bbox=self.bbox,
            unit=self.unit,
            dtype=self.image.array.dtype,
            photometric_scaling=self.photometric_scaling,
        )
        if adjustment is not None:
            if not (self._image.array.flags.owndata and self._image.array.flags.writeable):
                self._image = self._image.copy()
                self._backgrounds = self._backgrounds.copy()
            self.image.quantity += adjustment.quantity
        self._backgrounds._subtracted = name

    def serialize(self, archive: OutputArchive[Any]) -> VisitImageSerializationModel[Any]:
        return self._serialize_impl(VisitImageSerializationModel, archive)

    # This is slightly bad Liskov substitution - we're demanding M be a
    # VisitImageSerializationModel, not just a MaskedImageSerializationModel,
    # but that's because we know only `serialize` will call it.
    def _serialize_impl[M: VisitImageSerializationModel[Any]](  # type: ignore[override]
        self, model_type: type[M], archive: OutputArchive[Any]
    ) -> M:
        result = super()._serialize_impl(model_type, archive)
        match self._psf:
            # MyPy is able to figure things out here with this match statement,
            # but not a single isinstance check on the three types.
            case PiffWrapper():
                result.psf = archive.serialize_direct("psf", self._psf.serialize)
            case PSFExWrapper():
                result.psf = archive.serialize_direct("psf", self._psf.serialize)
            case GaussianPointSpreadFunction():
                result.psf = archive.serialize_direct("psf", self._psf.serialize)
            case _:
                raise TypeError(
                    f"Cannot serialize VisitImage with unrecognized PSF type {type(self._psf).__name__}."
                )
        assert result.sky_projection is not None, "VisitImage always has a sky_projection."
        result.obs_info = self.obs_info
        result.summary_stats = self.summary_stats
        result.bounds = self._bounds.serialize() if self._bounds != self.bbox else None
        result.detector = archive.serialize_direct("detector", self._detector.serialize)
        result.band = self.band
        result.photometric_scaling = (
            # MyPy can't quite follow the type union through the serialize
            # method return types.
            archive.serialize_direct(
                "photometric_scaling",
                self._photometric_scaling.serialize,
            )  # type: ignore[assignment]
            if self._photometric_scaling is not None
            else None
        )
        result.aperture_corrections = archive.serialize_direct(
            "aperture_corrections",
            functools.partial(ApertureCorrectionMapSerializationModel.serialize, self.aperture_corrections),
        )
        result.backgrounds = archive.serialize_direct("backgrounds", self._backgrounds.serialize)
        return result

    @staticmethod
    def _get_archive_tree_type[P: pydantic.BaseModel](
        pointer_type: type[P],
    ) -> type[VisitImageSerializationModel[P]]:
        """Return the serialization model type for this object for an archive
        type that uses the given pointer type.
        """
        return VisitImageSerializationModel[pointer_type]  # type: ignore

    @staticmethod
    def from_legacy(  # type: ignore[override]
        legacy: LegacyExposure,
        *,
        exposure_record: DimensionRecord | None,
        unit: astropy.units.UnitBase | None = None,
        plane_map: Mapping[str, MaskPlane] | None = None,
    ) -> VisitImage:
        """Convert from an `lsst.afw.image.Exposure` instance.

        Parameters
        ----------
        legacy
            An `lsst.afw.image.Exposure` instance that will share image and
            variance (but not mask) pixel data with the returned object.
        exposure_record
            The ``exposure`` dimension record for this observation, as a
            source of additional required metadata.  It is only consulted when
            the legacy metadata does not carry an embedded
            `~astro_metadata_translator.ObservationInfo` (flat ``OBS_INFO``
            cards); in that case pass `None` explicitly to convert without
            some ``ObservationInfo`` fields (with a warning).
        unit
            Units of the image.  If not provided, the ``BUNIT`` metadata
            key will be used, if available.
        plane_map
            A mapping from legacy mask plane name to the new plane name and
            description.  If `None` (default)
            `~tadpl.get_legacy_visit_image_mask_planes` is used.
        """
        from lsst.afw.image import setVisitInfoMetadata
        from lsst.daf.base import PropertyList

        if plane_map is None:
            plane_map = get_legacy_visit_image_mask_planes()
        legacy_wcs = legacy.getWcs()
        if legacy_wcs is None:
            raise ValueError("Exposure does not have a SkyWcs.")
        legacy_detector = legacy.getDetector()
        if legacy_detector is None:
            raise ValueError("Exposure does not have a Detector.")
        detector_bbox = Box.from_legacy(legacy_detector.getBBox())
        visit_info = legacy.info.getVisitInfo()
        if visit_info is None:
            raise ValueError("Exposure does not have a VisitInfo.")
        md = legacy.getMetadata()
        primary_header = md.to_astropy_header()
        # afw's ExposureReader strips the VisitInfo's header cards from its
        # metadata, but we want to include them in the FITS header we
        # attach.
        pl = PropertyList()
        setVisitInfoMetadata(pl, visit_info)
        primary_header.update(pl.to_astropy_header())
        telescope = primary_header.get("TELESCOP")
        obs_info = obs_info_from_legacy(
            visit_info,
            exposure_record,
            legacy_detector,
            detector_exposure_id=legacy.info.getId(),
            telescope=telescope,
            physical_filter=legacy.info.getFilter().physicalLabel or None,
            header=primary_header,
        )
        if exposure_record is not None:
            instrument = exposure_record.instrument
            visit = exposure_record.id  # assume visit ID == exposure ID; always true in practice
        else:
            instrument = visit_info.getInstrumentLabel()
            visit = visit_info.getId()
        opaque_fits_metadata = FitsOpaqueMetadata()
        metadata = opaque_fits_metadata.extract_legacy_primary_header(primary_header)
        instrumental_unit = opaque_fits_metadata.get_instrumental_unit() or astropy.units.electron
        hdr_unit: astropy.units.UnitBase | None = None
        if hdr_unit_str := md.get("BUNIT"):
            hdr_unit = parse_legacy_bunit(hdr_unit_str, instrumental_unit=instrumental_unit)
        if unit is None:
            unit = hdr_unit
        elif hdr_unit is not None and hdr_unit != unit:
            raise ValueError(f"BUNIT value {hdr_unit} disagrees with given unit {unit}.")
        sky_projection = SkyProjection.from_legacy(
            legacy_wcs,
            DetectorFrame(
                instrument=instrument,
                visit=visit,
                detector=legacy_detector.getId(),
                bbox=detector_bbox,
            ),
        )
        legacy_psf = legacy.getPsf()
        if legacy_psf is None:
            raise ValueError("Exposure file does not have a Psf.")
        psf = PointSpreadFunction.from_legacy(legacy_psf, bounds=detector_bbox)
        masked_image = MaskedImage.from_legacy(legacy.getMaskedImage(), unit=unit, plane_map=plane_map)
        legacy_summary_stats = legacy.info.getSummaryStats()
        legacy_ap_corr_map = legacy.info.getApCorrMap()
        legacy_polygon = legacy.info.getValidPolygon()
        legacy_photo_calib = legacy.info.getPhotoCalib()
        detector = Detector.from_legacy(
            legacy_detector, instrument=instrument, visit=visit, is_raw_assembled=True
        )
        if instrument == "LSSTCam":
            obs_info = _fix_lsstcam_detector_serial(obs_info, detector)
        result = VisitImage(
            image=masked_image.image.view(unit=unit),
            mask=masked_image.mask,
            variance=masked_image.variance,
            sky_projection=sky_projection,
            psf=psf,
            obs_info=obs_info,
            summary_stats=(
                ObservationSummaryStats.from_legacy(legacy_summary_stats)
                if legacy_summary_stats is not None
                else None
            ),
            detector=detector,
            aperture_corrections=(
                aperture_corrections_from_legacy(legacy_ap_corr_map)
                if legacy_ap_corr_map is not None
                else None
            ),
            bounds=Polygon.from_legacy(legacy_polygon) if legacy_polygon is not None else None,
            photometric_scaling=(
                field_from_legacy_photo_calib(
                    legacy_photo_calib, bounds=detector_bbox, instrumental_unit=instrumental_unit
                )
                if legacy_photo_calib is not None
                else None
            ),
            band=legacy.info.getFilter().bandLabel,
            metadata=metadata,
        )
        result._metadata["id"] = legacy.info.getId()
        result._opaque_metadata = opaque_fits_metadata
        return result

    def to_legacy(
        self, *, copy: bool | None = None, plane_map: Mapping[str, MaskPlane] | None = None
    ) -> LegacyExposure:
        """Convert to an `lsst.afw.image.Exposure` instance.

        Parameters
        ----------
        copy
            If `True`, always copy the image and variance pixel data.
            If `False`, return a view, and raise `TypeError` if the pixel data
            is read-only (this is not supported by afw).  If `None`, only copy
            if the pixel data is read-only.  Mask pixel data is always copied.
        plane_map
            A mapping from legacy mask plane name to the new plane name and
            description.  If `None` (default),
            `~tadpl.get_legacy_visit_image_mask_planes` is used.
        """
        from lsst.afw.image import Exposure as LegacyExposure
        from lsst.afw.image import FilterLabel as LegacyFilterLabel
        from lsst.obs.base.makeRawVisitInfoViaObsInfo import MakeRawVisitInfoViaObsInfo

        if plane_map is None:
            plane_map = get_legacy_visit_image_mask_planes()
        legacy_masked_image = super().to_legacy(copy=copy, plane_map=plane_map)
        result = LegacyExposure(legacy_masked_image, dtype=self.image.array.dtype)
        result_info = result.info
        result_info.setId(self._metadata.get("id"))
        result_info.setWcs(self.sky_projection.to_legacy())
        result_info.setDetector(self.detector.to_legacy())
        result_info.setFilter(LegacyFilterLabel.fromBandPhysical(self.band, self.obs_info.physical_filter))
        if self._photometric_scaling is not None:
            result_info.setPhotoCalib(self._photometric_scaling.to_legacy_photo_calib(self.unit))
        else:
            result_info.setPhotoCalib(BaseField.make_legacy_photo_calib(self.unit))
        self._fill_legacy_metadata(result_info.getMetadata())
        if isinstance(self._psf, LegacyPointSpreadFunction):
            result_info.setPsf(self._psf.legacy_psf)
        elif isinstance(self._psf, PiffWrapper | GaussianPointSpreadFunction):
            result_info.setPsf(self._psf.to_legacy())
        if isinstance(self.bounds, Polygon):
            result_info.setValidPolygon(self.bounds.to_legacy())
        if self.aperture_corrections:
            result_info.setApCorrMap(aperture_corrections_to_legacy(self.aperture_corrections))
        result_info.setVisitInfo(MakeRawVisitInfoViaObsInfo.observationInfo2visitInfo(self.obs_info))
        result_info.setSummaryStats(self.summary_stats.to_legacy())
        return result

    @staticmethod
    def read_legacy(  # type: ignore[override]
        filename: str,
        *,
        exposure_record: DimensionRecord | None,
        preserve_quantization: bool = False,
        plane_map: Mapping[str, MaskPlane] | None = None,
        component: Literal[
            "bbox",
            "image",
            "mask",
            "variance",
            "sky_projection",
            "psf",
            "detector",
            "photometric_scaling",
            "obs_info",
            "summary_stats",
            "aperture_corrections",
            "bounds",
            "unit",
        ]
        | None = None,
    ) -> Any:
        """Read a FITS file written by `lsst.afw.image.Exposure.writeFits`.

        Parameters
        ----------
        filename
            Full name of the file.
        exposure_record
            The ``exposure`` dimension record for this observation, as a
            source of additional required metadata.  It is only consulted when
            the legacy metadata does not carry an embedded
            `~astro_metadata_translator.ObservationInfo` (flat ``OBS_INFO``
            cards); in that case pass `None` explicitly to convert without
            some ``ObservationInfo`` fields (with a warning).
        preserve_quantization
            If `True`, ensure that writing the masked image back out again will
            exactly preserve quantization-compressed pixel values.  This causes
            the image and variance plane arrays to be marked as read-only and
            stores the original binary table data for those planes in memory.
            If the `~tadpl.MaskedImage` is copied, the precompressed pixel
            values are not transferred to the copy.
        plane_map
            A mapping from legacy mask plane name to the new plane name and
            description.  If `None` (default)
            `~tadpl.get_legacy_visit_image_mask_planes` is used.
        component
            A component to read instead of the full image.
        """
        from lsst.afw.image import ExposureFitsReader

        reader = ExposureFitsReader(filename)
        if component == "bbox":
            return Box.from_legacy(reader.readBBox())
        if component == "bounds":
            bbox = Box.from_legacy(reader.readBBox())
            if (legacy_polygon := reader.readValidPolygon()) is None:
                return bbox
            # Clip to the image, as the VisitImage constructor does.
            bounds = Polygon.from_legacy(legacy_polygon)
            return bounds if bbox.contains(bounds.bbox) else bounds.intersection(bbox)
        legacy_detector = reader.readDetector()
        if legacy_detector is None:
            raise ValueError(f"Exposure file {filename!r} does not have a Detector.")
        detector_bbox = Box.from_legacy(legacy_detector.getBBox())
        legacy_wcs = None
        if component in (None, "image", "mask", "variance", "sky_projection"):
            legacy_wcs = reader.readWcs()
            if legacy_wcs is None:
                raise ValueError(f"Exposure file {filename!r} does not have a SkyWcs.")
        legacy_exposure_info = reader.readExposureInfo()
        summary_stats = None
        if component in (None, "summary_stats"):
            legacy_stats = legacy_exposure_info.getSummaryStats()
            if legacy_stats is not None:
                summary_stats = ObservationSummaryStats.from_legacy(legacy_stats)
            if component == "summary_stats":
                return summary_stats
        if component in (None, "psf"):
            legacy_psf = reader.readPsf()
            if legacy_psf is None:
                raise ValueError(f"Exposure file {filename!r} does not have a Psf.")
            psf = PointSpreadFunction.from_legacy(legacy_psf, bounds=detector_bbox)
            if component == "psf":
                return psf
        aperture_corrections: ApertureCorrectionMap = {}
        if component in (None, "aperture_corrections"):
            legacy_ap_corr_map = reader.readApCorrMap()
            if legacy_ap_corr_map is not None:
                aperture_corrections = aperture_corrections_from_legacy(legacy_ap_corr_map)
            if component == "aperture_corrections":
                return aperture_corrections
        assert component in (
            None,
            "image",
            "mask",
            "variance",
            "sky_projection",
            "obs_info",
            "detector",
            "photometric_scaling",
            "unit",
        ), component  # for MyPy
        visit_info = legacy_exposure_info.getVisitInfo()
        if visit_info is None:
            raise ValueError(f"Exposure file {filename!r} does not have a VisitInfo.")
        filter_label = reader.readFilter()
        with astropy.io.fits.open(filename) as hdu_list:
            primary_header = hdu_list[0].header
            telescope = primary_header.get("TELESCOP")
            obs_info = obs_info_from_legacy(
                visit_info,
                exposure_record,
                legacy_detector,
                detector_exposure_id=legacy_exposure_info.getId(),
                telescope=str(telescope) if telescope is not None else None,
                physical_filter=filter_label.physicalLabel or None,
                header=primary_header,
            )
            if exposure_record is not None:
                instrument = exposure_record.instrument
                visit = exposure_record.id
            else:
                instrument = visit_info.getInstrumentLabel()
                visit = visit_info.getId()
            if component == "obs_info":
                if instrument == "LSSTCam":
                    obs_info = _fix_lsstcam_detector_serial(obs_info)
                return obs_info
            opaque_metadata = FitsOpaqueMetadata()
            # This extraction is destructive, so we need to be sure to pass
            # this opaque_metadata down to MaskedImage._read_legacy_hdus
            # so it doesn't try to extract it again.
            metadata = opaque_metadata.extract_legacy_primary_header(primary_header)
            if component == "unit":
                if (fits_unit := hdu_list[1].header.get("BUNIT")) is None:
                    return None
                return parse_legacy_bunit(fits_unit, opaque_metadata.get_instrumental_unit())
            if (instrumental_unit := opaque_metadata.get_instrumental_unit()) is None:
                instrumental_unit = astropy.units.electron
            photometric_scaling: Field | None = None
            if component in (None, "photometric_scaling"):
                legacy_photo_calib = reader.readPhotoCalib()
                if legacy_photo_calib is not None:
                    photometric_scaling = field_from_legacy_photo_calib(
                        legacy_photo_calib, bounds=detector_bbox, instrumental_unit=instrumental_unit
                    )
            if component == "photometric_scaling":
                return photometric_scaling
            if component in ("detector", None):
                detector = Detector.from_legacy(
                    legacy_detector, instrument=instrument, visit=visit, is_raw_assembled=True
                )
                if instrument == "LSSTCam":
                    obs_info = _fix_lsstcam_detector_serial(obs_info, detector)
                if component == "detector":
                    return detector
            assert component != "detector", "MyPy can't work this out from the above."
            sky_projection = SkyProjection.from_legacy(
                legacy_wcs,
                DetectorFrame(
                    instrument=instrument,
                    visit=visit,
                    detector=legacy_detector.getId(),
                    bbox=detector_bbox,
                ),
            )
            if component == "sky_projection":
                return sky_projection
            if plane_map is None:
                plane_map = get_legacy_visit_image_mask_planes()
            from_masked_image = MaskedImage._read_legacy_hdus(
                hdu_list,
                filename,
                opaque_metadata=opaque_metadata,
                preserve_quantization=preserve_quantization,
                plane_map=plane_map,
                component=component,
            )
        if component is not None:
            # This is the image, mask, or variance; attach the sky_projection
            # and obs_info and return
            return from_masked_image.view(sky_projection=sky_projection)
        legacy_polygon = reader.readValidPolygon()
        result = VisitImage(
            from_masked_image.image,
            mask=from_masked_image.mask,
            variance=from_masked_image.variance,
            sky_projection=sky_projection,
            psf=psf,
            detector=detector,
            obs_info=obs_info,
            summary_stats=summary_stats,
            aperture_corrections=aperture_corrections,
            bounds=Polygon.from_legacy(legacy_polygon) if legacy_polygon is not None else None,
            photometric_scaling=photometric_scaling,
            band=filter_label.bandLabel,
            metadata=metadata,
        )
        result._opaque_metadata = from_masked_image._opaque_metadata
        result._metadata["id"] = reader.readExposureId()
        return result


class VisitImageSerializationModel[P: pydantic.BaseModel](MaskedImageSerializationModel[P]):
    """A Pydantic model used to represent a serialized `VisitImage`."""

    SCHEMA_NAME: ClassVar[str] = "visit_image"
    SCHEMA_URL_BASE: ClassVar[str] = "https://images.lsst.io/schemas"
    SCHEMA_VERSION: ClassVar[str] = "1.1.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    PUBLIC_TYPE: ClassVar[type] = VisitImage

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
    # TODO[DM-56939]: the Any below turns a validation failure into an
    # AttributeError later, not an ArchiveReadError, so it doesn't quite get
    # the "read everything else if you can't read the PSF" behavior we want.
    psf: PiffSerializationModel | PSFExSerializationModel | GaussianPSFSerializationModel | Any = (
        pydantic.Field(union_mode="left_to_right", description="PSF model for the image.")
    )
    obs_info: ObservationInfo = pydantic.Field(
        description="Standardized description of visit metadata",
    )
    photometric_scaling: FieldSerializationModel | None = pydantic.Field(
        default=None,
        description="Scaling that can be used to multiply a post-ISR image to yield calibrated pixel values.",
    )
    summary_stats: ObservationSummaryStats = pydantic.Field(
        description="Summary statistics for the observation."
    )
    detector: DetectorSerializationModel = pydantic.Field(
        description="Geometry and electronic information for the detector."
    )
    aperture_corrections: ApertureCorrectionMapSerializationModel = pydantic.Field(
        default_factory=ApertureCorrectionMapSerializationModel,
        description="Aperture corrections, keyed by flux algorithm.",
    )
    bounds: BoundsSerializationModel | None = pydantic.Field(
        default=None,
        description="Pixel validity region, if different from the image bounding box.",
        exclude_if=is_none,
    )
    backgrounds: BackgroundMapSerializationModel = pydantic.Field(
        default_factory=BackgroundMapSerializationModel,
        description="Background models associated with this image.",
    )
    band: str = pydantic.Field(description="Short name of the bandpass filter.")

    def deserialize(
        self, archive: InputArchive[Any], *, bbox: Box | None = None, **kwargs: Any
    ) -> VisitImage:
        if kwargs:
            raise InvalidParameterError(f"Unrecognized parameters for VisitImage: {set(kwargs.keys())}.")
        self._patch_dp2_background_labels()
        masked_image = super().deserialize(archive, bbox=bbox)
        try:
            psf = self.psf.deserialize(archive)
        except ArchiveReadError as err:
            # Defer this until/unless somebody actually asks for the PSF.
            psf = err
        detector = self.detector.deserialize(archive)
        aperture_corrections = self.aperture_corrections.deserialize(archive)
        photometric_scaling = (
            self.photometric_scaling.deserialize(archive) if self.photometric_scaling is not None else None
        )
        return VisitImage(
            masked_image.image,
            mask=masked_image.mask,
            variance=masked_image.variance,
            psf=psf,
            sky_projection=masked_image.sky_projection,
            obs_info=self.obs_info,
            summary_stats=self.summary_stats,
            detector=detector,
            aperture_corrections=aperture_corrections,
            photometric_scaling=photometric_scaling,
            bounds=self.bounds.deserialize() if self.bounds is not None else None,
            backgrounds=self.backgrounds.deserialize(archive),
            band=self.band,
        )._finish_deserialize(self)

    def deserialize_component(self, component: str, archive: InputArchive[Any], **kwargs: Any) -> Any:
        if kwargs and component not in ("image", "mask", "variance", "masked_image"):
            raise InvalidParameterError(
                f"Unsupported parameters for VisitImage component {component}: {set(kwargs.keys())}."
            )
        self._patch_dp2_background_labels()
        if component == "masked_image":
            return super().deserialize(archive, **kwargs)
        if component == "bounds":
            return self.bounds.deserialize() if self.bounds is not None else self.bbox
        return super().deserialize_component(component, archive, **kwargs)

    def _patch_dp2_background_labels(self) -> None:
        """Detect and fix incorrect DP2 BackgroundMap.

        Most DP2 visit_image backgrounds were generated with the wrong
        background ("skyCorr") marked as the subtracted.  This method fixes
        that, and then renames the "subtracted" one to "source".
        """
        bad_collections = (
            "LSSTCam/runs/DRP/DP2/v30_0_11/DM-55926/visit_image_rewrite/20260909T171052Z",
            "LSSTCam/runs/DRP/DP2/v30_0_11/DM-55926/visit_image_rewrite/20260828T205140Z",
        )
        if self.butler_info is not None and self.butler_info.dataset.run in bad_collections:
            if (bg := self.backgrounds.fields.pop("subtracted", None)) is not None:
                self.backgrounds.fields["source"] = bg
                self.backgrounds.descriptions["source"] = self.backgrounds.descriptions.pop("subtracted")
                self.backgrounds.subtracted = "source"
            elif self.backgrounds.subtracted == "skyCorr":
                self.backgrounds.subtracted = None


# Serial numbers that were wrong in LSSTCam camera definitions before the
# DM-55080 fix: the R24 and R34 serial blocks were swapped, and one ITL sensor
# had a stale serial. Keys are detector IDs, values are correct serial.
_DM55080_DETECTOR_SERIALS: dict[int, str] = {
    108: "E2V-CCD250-140",
    109: "E2V-CCD250-314",
    110: "E2V-CCD250-302",
    111: "E2V-CCD250-298",
    112: "E2V-CCD250-305",
    113: "E2V-CCD250-318",
    114: "E2V-CCD250-304",
    115: "E2V-CCD250-301",
    116: "E2V-CCD250-385",
    153: "E2V-CCD250-160",
    154: "E2V-CCD250-411",
    155: "E2V-CCD250-256",
    156: "E2V-CCD250-253",
    157: "E2V-CCD250-194",
    158: "E2V-CCD250-231",
    159: "E2V-CCD250-224",
    160: "E2V-CCD250-189",
    161: "E2V-CCD250-134",
    173: "ITL-3800C-327",
}


def _fix_lsstcam_detector_serial(
    obs_info: ObservationInfo, detector: Detector | None = None
) -> ObservationInfo:
    assert obs_info.detector_num is not None
    expected = _DM55080_DETECTOR_SERIALS.get(obs_info.detector_num)
    if expected is None:
        return obs_info
    if detector is not None and detector.serial != expected:
        _LOG.warning(
            "Detector %d has camera-geometry serial %s, which predates the"
            " DM-55080 camera-definition fix; using %s.",
            detector.id,
            detector.serial,
            expected,
        )
        detector._attributes.serial = expected
    if obs_info.detector_serial != expected:
        with obs_info.edit_copy() as obs_info:
            obs_info.detector_serial = expected
    return obs_info
