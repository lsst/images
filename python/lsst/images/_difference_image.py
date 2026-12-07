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
    "DifferenceImage",
    "DifferenceImageSerializationModel",
    "DifferenceImageTemplateInfo",
    "DifferenceImageTemplateInput",
)

import logging
import math
import operator
import uuid
from collections.abc import Iterable, Mapping
from types import EllipsisType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import astropy.units
import pydantic
from astro_metadata_translator import ObservationInfo
from tadpl import (
    BackgroundMap,
    Bounds,
    Box,
    DetectorFrame,
    Image,
    Mask,
    MaskPlane,
    MaskSchema,
    NoOverlapError,
    Polygon,
    SkyProjection,
    TractFrame,
)
from tadpl.convolution_kernels import ConvolutionKernel, ConvolutionKernelSerializationModel
from tadpl.describe import DescribeOptions, FieldRole, Report, ReportField, ReportTable
from tadpl.fields import Field
from tadpl.psfs import PointSpreadFunction
from tadpl.serialization import (
    ArchiveReadError,
    InputArchive,
    InvalidParameterError,
    MetadataValue,
    OutputArchive,
)

from ._legacy_methods._geom import box_from_legacy, to_legacy_float_point
from ._legacy_methods._mask import get_legacy_difference_image_mask_planes
from ._legacy_methods._transforms._transform import transform_from_legacy
from ._observation_summary_stats import ObservationSummaryStats
from ._visit_image import VisitImage, VisitImageSerializationModel
from .aperture_corrections import ApertureCorrectionMap
from .cameras import Detector

if TYPE_CHECKING:
    from lsst.daf.butler import DataId, DimensionRecord

    try:
        from lsst.afw.geom import SkyWcs as LegacySkyWcs
        from lsst.afw.image import Exposure as LegacyExposure
        from lsst.geom import Box2I as LegacyBox2I
        from lsst.meas.algorithms import CoaddPsf as LegacyCoaddPsf
    except ImportError:
        type LegacyBox2I = Any  # type: ignore[no-redef]
        type LegacyExposure = Any  # type: ignore[no-redef]
        type LegacyCoaddPsf = Any  # type: ignore[no-redef]
        type LegacySkyWcs = Any  # type: ignore[no-redef]


_UNKNOWN_INSTRUMENT = "UNKNOWN"

_BOUNDS_MARGIN = 32.0
"""Distance, in coadd pixels, by which the detector's footprint in a coadd is
grown before a patch is clipped to it.  It must exceed twice the distance by
which a distorted detector edge curves away from the straight line between its
corners, and it limits how far outside the detector its WCS is evaluated.
"""


class DifferenceImage(VisitImage):
    """An image that is the PSF-matched difference of two other images.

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
        Values default to ``1.0``.  Any attached sky_projection is replaced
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
    kernel
        The convolution kernel used to match the (warped) template to the
        science image.
    templates
        Information about the template coadds that went into this difference
        image.
    metadata
        Arbitrary flexible metadata to associate with the image.

    Notes
    -----
    This class assumes that the difference has been performed on the pixel
    grid of the 'science image' (i.e. a single observation, like `VisitImage`),
    and most of the attributes of `DifferenceImage` correspond to the science
    image.  The 'template image' is assumed to be comprised of one or more
    resampled coadd images stitched together.

    The `DifferenceImage` class can also be used to represent the stitched
    template itself; while this makes the naming a bit confusing, the type has
    the right state to play this role.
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
        kernel: ConvolutionKernel | None = None,
        templates: Iterable[DifferenceImageTemplateInfo] | None = None,
        metadata: dict[str, MetadataValue] | None = None,
    ) -> None:
        super().__init__(
            image,
            mask=mask,
            variance=variance,
            mask_schema=mask_schema,
            sky_projection=sky_projection,
            bounds=bounds,
            obs_info=obs_info,
            summary_stats=summary_stats,
            photometric_scaling=photometric_scaling,
            psf=psf,
            detector=detector,
            aperture_corrections=aperture_corrections,
            backgrounds=backgrounds,
            band=band,
            metadata=metadata,
        )
        self._kernel = kernel
        self._templates = list(templates) if templates is not None else None

    @staticmethod
    def _from_visit_image(
        visit_image: VisitImage,
        kernel: ConvolutionKernel | None,
        templates: Iterable[DifferenceImageTemplateInfo] | None,
    ) -> DifferenceImage:
        return visit_image._transfer_metadata(
            DifferenceImage(
                visit_image.image,
                mask=visit_image.mask,
                variance=visit_image.variance,
                sky_projection=visit_image.sky_projection,
                bounds=visit_image.bounds,
                obs_info=visit_image.obs_info,
                summary_stats=visit_image.summary_stats,
                photometric_scaling=visit_image.photometric_scaling,
                psf=visit_image._psf,  # get private attr to avoid triggering on ArchiveReadError early.
                detector=visit_image.detector,
                aperture_corrections=visit_image.aperture_corrections,
                backgrounds=visit_image.backgrounds,
                kernel=kernel,
                templates=templates,
                band=visit_image.band,
            ),
        )

    @property
    def kernel(self) -> ConvolutionKernel:
        """The convolution kernel used to match the (warped) template
        to the science image (`~tadpl.convolution_kernels.ConvolutionKernel`).
        """
        if self._kernel is None:
            raise AttributeError("This difference image does not have a kernel attached.")
        return self._kernel

    @kernel.setter
    def kernel(self, kernel: ConvolutionKernel) -> None:
        self._kernel = kernel

    @kernel.deleter
    def kernel(self) -> None:
        self._kernel = None

    @property
    def templates(self) -> list[DifferenceImageTemplateInfo]:
        """Information about the template coadds that went into this
        difference image (`list` [`DifferenceImageTemplateInfo`]).
        """
        if self._templates is None:
            raise AttributeError("This difference image does not have any template information attached.")
        return self._templates

    @templates.setter
    def templates(self, templates: Iterable[DifferenceImageTemplateInfo]) -> None:
        self._templates = list(templates)

    @templates.deleter
    def templates(self) -> None:
        self._templates = None

    def __getitem__(self, bbox: Box | EllipsisType) -> DifferenceImage:
        if bbox is ...:
            return self
        return self._from_visit_image(
            super().__getitem__(bbox), kernel=self._kernel, templates=self._templates
        )

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this difference image.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Rendering options; forwarded to the base-class report.
        """
        report = super()._describe(options)
        report.type_name = "DifferenceImage"
        report.summary = f"DifferenceImage({self.image!s}, {list(self.mask.schema.names)})"
        if options.brief:
            return report
        if self._templates:
            fields, table = DifferenceImageTemplateInfo._describe_templates(self._templates)
            report.fields.extend(fields)
            report.tables.append(table)
        if self._kernel is not None:
            report.children["kernel"] = self._kernel._describe(options.for_child())
        return report

    def copy(self, *, copy_detector: bool = False) -> DifferenceImage:
        """Deep-copy the difference image.

        Parameters
        ----------
        copy_detector
            Whether to deep-copy the `detector` attribute.
        """
        return self._from_visit_image(
            super().copy(copy_detector=copy_detector), kernel=self._kernel, templates=self._templates
        )

    def convert_unit(
        self,
        unit: astropy.units.UnitBase = astropy.units.nJy,
        copy: Literal["as-needed"] | bool = True,
        copy_detector: bool = False,
    ) -> DifferenceImage:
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
        `DifferenceImage`
            An image with the given units.
        """
        return self._from_visit_image(
            super().convert_unit(unit, copy=copy, copy_detector=copy_detector),
            kernel=self._kernel,
            templates=self._templates,
        )

    def serialize(self, archive: OutputArchive[Any]) -> DifferenceImageSerializationModel[Any]:
        result = self._serialize_impl(DifferenceImageSerializationModel, archive)
        if self._kernel is not None:
            result.kernel = archive.serialize_direct("kernel", self._kernel.serialize)
        else:
            result.kernel = None
        result.templates = self._templates
        return result

    @staticmethod
    def _get_archive_tree_type[P: pydantic.BaseModel](
        pointer_type: type[P],
    ) -> type[DifferenceImageSerializationModel[P]]:
        """Return the serialization model type for this object for an archive
        type that uses the given pointer type.
        """
        return DifferenceImageSerializationModel[pointer_type]  # type: ignore

    @staticmethod
    def from_legacy(
        legacy: LegacyExposure,
        *,
        exposure_record: DimensionRecord | None,
        unit: astropy.units.UnitBase | None = None,
        plane_map: Mapping[str, MaskPlane] | None = None,
    ) -> DifferenceImage:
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
            description.  If `None` (default),
            `get_legacy_difference_image_mask_planes` is used.
        """
        if plane_map is None:
            plane_map = get_legacy_difference_image_mask_planes()
        return DifferenceImage._from_visit_image(
            VisitImage.from_legacy(legacy, unit=unit, plane_map=plane_map, exposure_record=exposure_record),
            kernel=None,
            templates=None,
        )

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
            `get_legacy_difference_image_mask_planes` is used.
        """
        if plane_map is None:
            plane_map = get_legacy_difference_image_mask_planes()
        return super().to_legacy(copy=copy, plane_map=plane_map)

    @staticmethod
    def read_legacy(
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
            description.  If `None` (default),
            `get_legacy_difference_image_mask_planes` is used.
        component
            A component to read instead of the full image.
        """
        if plane_map is None:
            plane_map = get_legacy_difference_image_mask_planes()
        result = VisitImage.read_legacy(
            filename,
            exposure_record=exposure_record,
            preserve_quantization=preserve_quantization,
            plane_map=plane_map,
            component=component,
        )
        if component is None:
            return DifferenceImage._from_visit_image(result, kernel=None, templates=None)
        return result


class DifferenceImageTemplateInput(pydantic.BaseModel, ser_json_inf_nan="constants"):
    """Information about an image that was coadded into a template."""

    visit: int = pydantic.Field(description="ID of the visit of the input image.")
    detector: int = pydantic.Field(description="ID of the detector of the input image.")
    mid_mjd_tai: float = pydantic.Field(
        description="Mid-exposure time of the input image, as a Modified Julian Date (TAI)."
    )
    weight: float = pydantic.Field(description="Weight of the input image in the coadd.")
    bounds: Polygon = pydantic.Field(
        description=(
            "The part of the science image covered by the input image's warp, in the science image's pixel "
            "coordinate system."
        )
    )


class DifferenceImageTemplateInfo(pydantic.BaseModel, ser_json_inf_nan="constants"):
    """Information about how a template image contributed to a difference
    image.
    """

    skymap: str = pydantic.Field(description="Name of the skymap that defines the tract/patch tiling.")
    tract: int = pydantic.Field(description="ID of the tract (each tract is a different projection).")
    patch: int = pydantic.Field(
        description="ID of the patch (all patches within a tract share a projection)."
    )
    dataset_id: uuid.UUID = pydantic.Field(
        description="Universally unique butler identifier for this template.",
    )
    dataset_run: str = pydantic.Field(description="Name of the butler RUN collection for this template.")
    bounds: Polygon = pydantic.Field(
        description=(
            "The approximate intersection of the template and the science image, "
            "in the science image's pixel coordinate system."
        )
    )
    psf_shape_xx: float = pydantic.Field(description="Second moment of the effective PSF of the template.")
    psf_shape_yy: float = pydantic.Field(description="Second moment of the effective PSF of the template.")
    psf_shape_xy: float = pydantic.Field(description="Second moment of the effective PSF of the template.")
    psf_shape_flag: bool = pydantic.Field(
        description="Flag set if the second moments of the effective template PSF could not be computed."
    )
    instrument: str = pydantic.Field(
        default=_UNKNOWN_INSTRUMENT,
        description=(
            "Name of the instrument whose observations were coadded to make this template, "
            "or 'UNKNOWN' if it could not be determined."
        ),
    )
    inputs: list[DifferenceImageTemplateInput] = pydantic.Field(
        default_factory=list,
        description=(
            "Information about the images coadded into the template that cover any part of the "
            "science image; empty if they were not recorded."
        ),
    )

    @staticmethod
    def from_legacy(
        detector_frame: DetectorFrame,
        legacy_template_psf: LegacyCoaddPsf,
        legacy_template_metadata: Mapping[str, Any],
        coadd_data_ids_by_uuid: Mapping[uuid.UUID, DataId],
        coadd_dataset_type: str = "template_coadd",
        log: logging.Logger | None = None,
        instrument: str | None = None,
    ) -> list[DifferenceImageTemplateInfo]:
        """Construct a list of template information structs from information
        stored in a legacy stitched template image.

        Parameters
        ----------
        detector_frame
            Coordinate system and bounding box of the science image.
        legacy_template_psf
            The lazy-evaluation PSF model for the stitched template; used to
            extract the tract and patch IDs of the coadds actually used and
            their PSF models.
        legacy_template_metadata
            The FITS-style metadata of the stitched template; used to extract
            butler UUIDs and RUN collection names for all *potential* input
            coadds.
        coadd_data_ids_by_uuid
            A mapping from butler dataset ID to ``{tract, patch, band}`` data
            ID for all coadds that may have contributed to the template.  May
            be a much larger superset of the needed datasets.
        coadd_dataset_type
            The name of the coadd template dataset type.
        log
            Logger to use for diagnostic messages.
        instrument
            Name of the instrument whose observations were coadded to make the
            templates, or `None` if it is not known; an unknown instrument is
            recorded as ``"UNKNOWN"``.

        Returns
        -------
        `list` [`DifferenceImageTemplateInfo`]
            One struct for each input coadd that overlaps the science image,
            sorted by tract and patch.

        Raises
        ------
        KeyError
            Raised if a PSF component's ``(tract, patch)`` has no matching
            input coadd in the metadata, or if an input coadd's dataset ID is
            missing from ``coadd_data_ids_by_uuid``.
        RuntimeError
            Raised if the input coadds come from more than one skymap.

        See Also
        --------
        from_legacy_psf
        """
        n_inputs = legacy_template_metadata["LSST BUTLER N_INPUTS"]
        butler_info: dict[tuple[int, int], tuple[uuid.UUID, str]] = {}
        skymap: str | None = None
        for n in range(n_inputs):
            if legacy_template_metadata[f"LSST BUTLER INPUT {n} DATASETTYPE"] == coadd_dataset_type:
                input_id = uuid.UUID(legacy_template_metadata[f"LSST BUTLER INPUT {n} ID"])
                input_run = legacy_template_metadata[f"LSST BUTLER INPUT {n} RUN"]
                input_data_id = coadd_data_ids_by_uuid[input_id]
                if skymap is None:
                    skymap = cast(str, input_data_id["skymap"])
                elif skymap != input_data_id["skymap"]:
                    raise RuntimeError("Cannot handle multiple skymaps in the inputs to a single template.")
                butler_info[cast(int, input_data_id["tract"]), cast(int, input_data_id["patch"])] = (
                    input_id,
                    input_run,
                )
        return DifferenceImageTemplateInfo.from_legacy_psf(
            detector_frame,
            legacy_template_psf,
            cast(str, skymap),
            butler_info,
            log=log,
            instrument=instrument,
        )

    @staticmethod
    def from_legacy_psf(
        detector_frame: DetectorFrame,
        legacy_template_psf: LegacyCoaddPsf,
        skymap: str,
        butler_info: Mapping[tuple[int, int], tuple[uuid.UUID, str]],
        log: logging.Logger | None = None,
        instrument: str | None = None,
    ) -> list[DifferenceImageTemplateInfo]:
        """Construct a list of template information structs from a legacy
        stitched template PSF and butler provenance held by the caller.

        Parameters
        ----------
        detector_frame
            Coordinate system and bounding box of the science image.
        legacy_template_psf
            The lazy-evaluation PSF model for the stitched template; used to
            extract the tract and patch IDs of the coadds actually used and
            their PSF models.
        skymap
            Name of the skymap that defines the tract and patch tiling.
        butler_info
            A mapping from ``(tract, patch)`` to the butler dataset ID and
            RUN collection name of that coadd.  May be a superset of the
            coadds that contributed to the template.
        log
            Logger to use for diagnostic messages.
        instrument
            Name of the instrument whose observations were coadded to make the
            templates, or `None` if it is not known; an unknown instrument is
            recorded as ``"UNKNOWN"``.

        Returns
        -------
        `list` [`DifferenceImageTemplateInfo`]
            One struct for each input coadd that overlaps the science image,
            sorted by tract and patch.

        Raises
        ------
        KeyError
            Raised if a PSF component's ``(tract, patch)`` is missing from
            ``butler_info``.

        See Also
        --------
        from_legacy

        Notes
        -----
        A task that builds the template has its input coadd references in
        hand and can call this directly.  `from_legacy` is for a caller that
        has only the stored template, and reads the same provenance out of
        its FITS metadata.
        """
        from lsst.afw.geom import makeWcsPairTransform

        result: list[DifferenceImageTemplateInfo] = []
        # A "component" of this PSF is an input {tract, patch} coadd.
        for n in range(legacy_template_psf.getComponentCount()):
            tract = legacy_template_psf.getTract(n)
            patch = legacy_template_psf.getPatch(n)
            dataset_id, dataset_run = butler_info[tract, patch]
            patch_bbox = box_from_legacy(legacy_template_psf.getBBox(n))
            coadd_frame = TractFrame(
                skymap=skymap,
                tract=tract,
                # This bbox is supposed to be the full tract bbox, but this
                # frame is just a temporary and we don't have access to that.
                # (If this ever becomes not-a-temporary, we could add a skymap
                # argument).
                bbox=patch_bbox,
            )
            detector_to_coadd = transform_from_legacy(
                makeWcsPairTransform(
                    # CoaddPsf method names did not anticipate being used for
                    # detector-level templates, so this is confusing:
                    legacy_template_psf.getCoaddWcs(),  # this is the template_detector WCS!
                    legacy_template_psf.getWcs(n),  # this is the template_coadd WCS!
                ),
                detector_frame,
                coadd_frame,
            )
            coadd_to_detector = detector_to_coadd.inverted()
            try:
                # We clip the patch to the detector's footprint in the coadd
                # frame before transforming it to the detector frame, because
                # detector WCSs can be polynomials that extrapolate badly far
                # beyond the detector bounding box. Coadd WCSs in contrast are
                # simple projections.  The footprint has straight edges between
                # the detector corners, which a distorted detector edge curves
                # away from, so it is grown to contain the whole detector.
                # Intersecting with the detector box in its own frame then
                # gives exact detector edges, and patches that meet along an
                # edge transform the same vertices, so no part of the detector
                # falls between them.
                footprint = detector_frame.bbox.transform(detector_to_coadd).dilated_by(_BOUNDS_MARGIN)
                bounds = (
                    footprint.intersection(patch_bbox)
                    .transform(coadd_to_detector)
                    .intersection(detector_frame.bbox)
                )
                if isinstance(bounds, Box):
                    bounds = Polygon.from_box(bounds)
                assert isinstance(bounds, Polygon), (
                    "The operations above should not change the region's fundamental topology."
                )
            except NoOverlapError:
                if log is not None:
                    log.exception(
                        "No overlap with tract=%s, patch=%s; skipping provenance for that template.",
                        tract,
                        patch,
                    )
                continue
            try:
                psf_shape = legacy_template_psf.computeShape(to_legacy_float_point(bounds.centroid))
            except Exception:
                if log is not None:
                    log.exception(
                        "Could not compute PSF shape for template coadd with tract=%s, patch=%s", tract, patch
                    )
                else:
                    raise
                psf_shape = None
            result.append(
                DifferenceImageTemplateInfo(
                    skymap=skymap,
                    tract=tract,
                    patch=patch,
                    dataset_id=dataset_id,
                    dataset_run=dataset_run,
                    bounds=bounds,
                    psf_shape_xx=psf_shape.getIxx() if psf_shape is not None else math.nan,
                    psf_shape_yy=psf_shape.getIyy() if psf_shape is not None else math.nan,
                    psf_shape_xy=psf_shape.getIxy() if psf_shape is not None else math.nan,
                    psf_shape_flag=psf_shape is None,
                    instrument=instrument if instrument is not None else _UNKNOWN_INSTRUMENT,
                )
            )
        result.sort(key=lambda item: (item.tract, item.patch))
        return result

    _HOISTABLE_REPORT_VALUES: ClassVar[tuple[tuple[str, str, str], ...]] = (
        ("skymap", "skymap", "Skymap"),
        ("dataset_run", "template run", "Run"),
    )
    """Template attributes a report shows once above the templates table when
    every template carries the same one, as ``(attribute, field label, column
    header)``.

    A value belongs here when it is wide enough to crowd the table and usually
    uniform across a difference image's templates, and when it does not
    identify the row: see the notes on `_describe_templates`.  Adding an
    attribute here is all it takes to cover it; a value that turns out to vary
    falls back to its column on its own.
    """

    def _report_psf_sigma(self) -> str:
        """Return the determinant radius of a template's effective PSF,
        formatted for a report cell.

        Returns
        -------
        sigma : `str`
            Determinant radius in pixels, or ``"n/a"`` where the second moments
            do not describe an ellipse.

        Notes
        -----
        This is the same quantity as `ObservationSummaryStats.psfSigma`, so the
        template PSFs can be compared directly against the science image's.
        """
        if self.psf_shape_flag:
            return "n/a"
        determinant = self.psf_shape_xx * self.psf_shape_yy - self.psf_shape_xy**2
        if not math.isfinite(determinant) or determinant <= 0.0:
            return "n/a"
        return f"{determinant**0.25:.3f}"

    @staticmethod
    def _describe_templates(
        templates: list[DifferenceImageTemplateInfo],
    ) -> tuple[list[ReportField], ReportTable]:
        """Return the report elements describing a difference image's
        templates.

        Parameters
        ----------
        templates
            Templates to describe; must not be empty.

        Returns
        -------
        fields : `list` [ `~lsst.images.ReportField` ]
            The `_HOISTABLE_REPORT_VALUES` that every template shares.
        table : `~lsst.images.ReportTable`
            One row per template.

        Notes
        -----
        Some of what a template carries is usually, but not dependably, the
        same for every template of one difference image, and is long enough to
        crowd out the columns that do differ.  Each such value is shown once
        above the table where every template shares it, and stays a column
        where they do not, so nothing is lost when the usual case does not
        hold.  `_HOISTABLE_REPORT_VALUES` lists them.

        What identifies a row is never hoisted, however uniform it happens to
        be.  A detector overlapping a single tract gives every template the
        same tract, but tract and patch together name the coadd a row
        describes, and splitting that pair between a field and a column would
        leave each row unable to say what it is.
        """
        fields: list[ReportField] = []
        columns: list[str] = []
        getters: list[Any] = []
        for attribute, label, column in DifferenceImageTemplateInfo._HOISTABLE_REPORT_VALUES:
            getter = operator.attrgetter(attribute)
            values = {getter(template) for template in templates}
            if len(values) == 1:
                fields.append(ReportField(label=label, value=values.pop(), role=FieldRole.DERIVED))
            else:
                columns.append(column)
                getters.append(getter)
        columns.extend(["Tract", "Patch", "PSF \N{GREEK SMALL LETTER SIGMA}"])
        getters.extend([lambda t: t.tract, lambda t: t.patch, DifferenceImageTemplateInfo._report_psf_sigma])
        if any(template.psf_shape_flag for template in templates):
            columns.append("PSF flag")
            getters.append(lambda t: "set" if t.psf_shape_flag else "")
        columns.append("Dataset ID")
        getters.append(lambda t: t.dataset_id)
        return fields, ReportTable(
            title="Templates",
            columns=columns,
            rows=[[getter(template) for getter in getters] for template in templates],
        )


class DifferenceImageSerializationModel[P: pydantic.BaseModel](VisitImageSerializationModel[P]):
    """A Pydantic model used to represent a serialized `DifferenceImage`."""

    SCHEMA_NAME: ClassVar[str] = "difference_image"
    SCHEMA_URL_BASE: ClassVar[str] = "https://images.lsst.io/schemas"
    SCHEMA_VERSION: ClassVar[str] = "1.3.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    PUBLIC_TYPE: ClassVar[type] = DifferenceImage

    kernel: ConvolutionKernelSerializationModel | None = pydantic.Field(
        description="The convolution kernel used to match the (warped) template to the science image."
    )
    templates: list[DifferenceImageTemplateInfo] | None = pydantic.Field(
        description="Information about the template coadds that went into this difference image"
    )

    def deserialize(
        self, archive: InputArchive[Any], *, bbox: Box | None = None, **kwargs: Any
    ) -> DifferenceImage:
        if kwargs:
            raise InvalidParameterError(f"Unrecognized parameters for DifferenceImage: {set(kwargs.keys())}.")
        kernel = self.kernel.deserialize(archive) if self.kernel is not None else None
        return DifferenceImage._from_visit_image(
            super().deserialize(archive, bbox=bbox), kernel=kernel, templates=self.templates
        )

    def deserialize_component(self, component: str, archive: InputArchive[Any], **kwargs: Any) -> Any:
        if kwargs and component not in ("image", "mask", "variance", "masked_image"):
            raise InvalidParameterError(
                f"Unsupported parameters for DifferenceImage component {component}: {set(kwargs.keys())}."
            )
        return super().deserialize_component(component, archive, **kwargs)
