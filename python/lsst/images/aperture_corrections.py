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
    "ApertureCorrectionMap",
    "ApertureCorrectionMapSerializationModel",
    "aperture_corrections_from_legacy",
    "aperture_corrections_to_legacy",
)

from typing import TYPE_CHECKING, Any, ClassVar, cast, final

import pydantic
from tadpl.fields import Field, FieldSerializationModel
from tadpl.serialization import ArchiveTree, InputArchive, InvalidParameterError, OutputArchive

from ._legacy_methods._dispatch import to_legacy
from ._legacy_methods.fields._concrete import field_from_legacy

if TYPE_CHECKING:
    try:
        from lsst.afw.image import ApCorrMap as LegacyApCorrMap
    except ImportError:
        type LegacyApCorrMap = Any  # type: ignore[no-redef]

type ApertureCorrectionMap = dict[str, Field]


def aperture_corrections_from_legacy(legacy_ap_corr_map: LegacyApCorrMap) -> ApertureCorrectionMap:
    """Convert a `lsst.afw.image.ApCorrMap` instance to a `dict` mapping
    `str` algorithm name to `~tadpl.fields.BaseField`.

    Parameters
    ----------
    legacy_ap_corr_map
        Legacy aperture correction map to convert.
    """
    return {name: field_from_legacy(legacy_field) for name, legacy_field in legacy_ap_corr_map.items()}


def aperture_corrections_to_legacy(aperture_corrections: ApertureCorrectionMap) -> LegacyApCorrMap:
    """Convert from a `dict` (mapping `str` algorithm name to
    `~tadpl.fields.BaseField`) to a `lsst.afw.image.ApCorrMap` instance.

    Parameters
    ----------
    aperture_corrections
        Aperture correction map to convert to the legacy type.
    """
    from lsst.afw.image import ApCorrMap

    result = ApCorrMap()
    for name, field in aperture_corrections.items():
        # Not all Field types have a to_legacy, but the ones we care about do;
        # if we're wrong about that, the AttributeError is probably the best
        # we can do.
        result[name] = to_legacy(field)
    return result


@final
class ApertureCorrectionMapSerializationModel(ArchiveTree):
    """Serialization model for aperture correction maps.

    Notes
    -----
    The in-memory aperture correction map type is just a `dict` from `str` to
    `~tadpl.fields.BaseField`, so the `serialize` and `deserialize` methods are
    defined here.
    """

    SCHEMA_NAME: ClassVar[str] = "aperture_correction_map"
    SCHEMA_URL_BASE: ClassVar[str] = "https://images.lsst.io/schemas"
    SCHEMA_VERSION: ClassVar[str] = "1.0.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    PUBLIC_TYPE: ClassVar[type] = dict

    fields: dict[str, FieldSerializationModel] = pydantic.Field(
        default_factory=dict,
        description="Mapping from flux algorithm name to the aperture correction field for that algorithm.",
    )

    @staticmethod
    def serialize(
        map: ApertureCorrectionMap, archive: OutputArchive[Any]
    ) -> ApertureCorrectionMapSerializationModel:
        """Write an aperture correction map to an archive.

        Parameters
        ----------
        map
            Aperture correction map to serialize.
        archive
            Archive to write to.
        """
        result = ApertureCorrectionMapSerializationModel()
        for name, field in map.items():
            result.fields[name] = cast(
                FieldSerializationModel, archive.serialize_direct(f"fields/{name}", field.serialize)
            )
        return result

    def deserialize(self, archive: InputArchive[Any], **kwargs: Any) -> ApertureCorrectionMap:
        """Read an aperture correction map from an archive.

        Parameters
        ----------
        archive
            Archive to read from.
        **kwargs
            Unsupported keyword arguments are accepted only to provide
            better error messages (raising
            `~tadpl.serialization.InvalidParameterError`).
        """
        if kwargs:
            raise InvalidParameterError(f"Unrecognized parameters for Image: {set(kwargs.keys())}.")
        return {name: field.deserialize(archive) for name, field in self.fields.items()}
