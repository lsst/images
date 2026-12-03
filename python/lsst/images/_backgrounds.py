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

__all__ = ("Background", "BackgroundMap", "BackgroundMapSerializationModel")

import dataclasses
import sys
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, ClassVar, cast, final

import astropy.units
import numpy as np
import pydantic

from ._geom import Box
from ._image import Image
from .describe import DescribableMixin, DescribeOptions, FieldRole, Report, ReportField
from .fields import Field, FieldSerializationModel, compute_unit_conversion_scaling
from .serialization import ArchiveTree, InputArchive, InvalidParameterError, OutputArchive

_SUBTRACTED = "[SUBTRACTED]"
"""Marker naming the background that was subtracted from the image."""


@dataclasses.dataclass(frozen=True)
class Background:
    """A named background model and optional description."""

    name: str
    """A unique name for this background."""

    field: Field
    """The actual background model itself."""

    description: str = ""
    """A description of how the background model was produced and/or how it
    should be used.
    """


class BackgroundMap(DescribableMixin, Mapping[str, Background]):
    """A mapping of background models associated with an image.

    Unlike most image characterization objects, the best background model
    often depends on the science case, and hence we may want to associate more
    than one with an image.

    Parameters
    ----------
    backgrounds
        Background models to include in the map.  All fields must have units.
    subtracted
        Name of the background that has been subtracted from the image, or
        `None` if no background has been subtracted.

    Notes
    -----
    Any object that holds a `BackgroundMap` and hence uses its `subtracted`
    property to mark which background was subtracted in its pixels needs to
    make sure its background map is copied if and only if the affected pixels
    are copied when constructing a new instance.
    """

    def __init__(self, backgrounds: Iterable[Background] = (), subtracted: str | None = None) -> None:
        self._backgrounds = {b.name: b for b in backgrounds}
        self._subtracted = subtracted
        if isinstance(self._subtracted, str) and self._subtracted not in self._backgrounds:
            raise KeyError(f"Subtracted background {self._subtracted!r} not present in map.")
        if unitless := [b.name for b in self._backgrounds.values() if b.field.unit is None]:
            raise ValueError(f"Background fields {unitless} do not have units.")

    @property
    def subtracted(self) -> Background | None:
        """The background subtracted from this image (`Background` | `None`).

        Notes
        -----
        If `None`, none of the backgrounds in this map were subtracted from
        the image.  This does not necessarily mean no background at all was
        subtracted (e.g. in a coadd, backgrounds are generally subtracted from
        the input images before they are combined, and the sum of those
        backgrounds may not be available in a coadd background map.)
        """
        if self._subtracted is None:
            return None
        return self._backgrounds[self._subtracted]

    def __iter__(self) -> Iterator[str]:
        return iter(self._backgrounds.keys())

    def __getitem__(self, key: str) -> Background:
        return self._backgrounds[key]

    def __len__(self) -> int:
        return len(self._backgrounds)

    if "sphinx" in sys.modules:
        # The Python standard library docstring is not valid reStructuredText,
        # but the true signature (with involves overloads) is complicated.
        def get[V](self, key: str, default: V | None = None) -> Background | V | None:  # type: ignore
            """Return the background with the given key or the given default
            value.
            """
            return super().get(key, default)

    def copy(self) -> BackgroundMap:
        """Return a copy of the background map."""
        return BackgroundMap(self.values(), self._subtracted)

    def add(self, name: str, field: Field, description: str = "", *, is_subtracted: bool = False) -> None:
        """Add a new background to the map.

        Parameters
        ----------
        name
            Unique name for this background model.
        field
            The background field itself.
        description
            A description of how this background model was produced and/or how
            it should be used.
        is_subtracted
            Whether this background is the one that was subtracted from the
            image this background map is attached to.

        Notes
        -----
        There are no guards against ``is_subtracted=True`` being passed for
        multiple different backgrounds; correctness is up to the caller.  Note
        that we only allow one background to be subtracted at once
        (incremental backgrounds should be modeled via `.fields.SumField`, not
        multiple named entries in this map).
        """
        if name in self._backgrounds:
            raise KeyError(f"A background with name {name!r} already exists.")
        self._backgrounds[name] = Background(name, field, description)
        if is_subtracted:
            self._subtracted = name

    def _render_adjustment(
        self,
        name: str | None,
        bbox: Box,
        unit: astropy.units.UnitBase,
        *,
        dtype: np.typing.DTypeLike = np.float32,
        photometric_scaling: Field | None = None,
    ) -> Image | None:
        """Return an image of the background adjustment to add to an image
        whose currently subtracted background is `subtracted` and whose new
        subtracted background is given by ``name``.

        Parameters
        ----------
        name
            Name of the background to subtract, or `None` to restore the
            original background.
        bbox
            Bounding box of the image in which the background is rendered.
        unit
            Target units of the adjustment image.
        dtype
            Numpy data type for the rendered image.
        photometric_scaling
            A field that can be used to map backgrounds to different units.
        """
        current_bg = self.subtracted
        if current_bg is not None and name == current_bg.name:
            return None
        adjustment: np.ndarray | None = None
        factor: np.ndarray | float | None = None
        if current_bg is not None:
            adjustment = current_bg.field.render(bbox, dtype=dtype).array
            if (
                factor := compute_unit_conversion_scaling(
                    current_bg.field.unit,
                    unit,
                    photometric_scaling,
                    bbox=bbox,
                    dtype=dtype,
                )
            ) is not None:
                adjustment *= factor
        if name is not None:
            new_bg = self[name]
            readjustment = new_bg.field.render(bbox, dtype=dtype).array
            if new_bg.field.unit != unit:
                if current_bg is None or new_bg.field.unit != current_bg.field.unit:
                    factor = compute_unit_conversion_scaling(
                        new_bg.field.unit,
                        unit,
                        photometric_scaling,
                        bbox=bbox,
                        dtype=dtype,
                    )
                if factor is not None:
                    readjustment *= factor
            if adjustment is None:
                adjustment = readjustment
                adjustment *= -1
            else:
                adjustment -= readjustment
        if adjustment is None:
            return None
        return Image(adjustment, bbox=bbox, unit=unit)

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this background map.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Rendering options; forwarded to the background models.

        Notes
        -----
        The report is ``inline``, so a composite that holds a map shows only
        the summary line.  The children below are what a map describes on its
        own, where the background models themselves are the point.

        Uses bold text and an explicit annotations to indicate which background
        has been subtracted.
        """
        subtracted_name = self._subtracted
        names = list(self._backgrounds)
        if not names:
            summary = "no backgrounds"
        elif subtracted_name is None:
            summary = f"{', '.join(names)} (none subtracted)"
        else:
            others = [name for name in names if name != subtracted_name]
            summary = f"**{subtracted_name} {_SUBTRACTED}**"
            if others:
                summary = f"{summary}; also: {', '.join(others)}"
        children: dict[str, Report] = {}
        if not options.brief:
            child = options.for_child()
            for name, background in self._backgrounds.items():
                # The model builds its own report; putting the background's
                # attributes at the top of it keeps them beside the model they
                # describe, rather than behind another level of nesting.
                report = background.field._describe(child)
                if name == subtracted_name:
                    # Add marker to indicate this background was subtracted.
                    report.title = f"{report._heading} **{_SUBTRACTED}**"
                    report.emphasis_markup = True
                if background.description:
                    report.fields.insert(
                        0,
                        ReportField(
                            label="description",
                            value=background.description,
                            role=FieldRole.DERIVED,
                        ),
                    )
                children[name] = report
        return Report(
            type_name="BackgroundMap",
            summary=summary,
            children=children,
            inline=True,
            emphasis_markup=subtracted_name is not None,
        )

    def serialize(self, archive: OutputArchive[Any]) -> BackgroundMapSerializationModel:
        """Write a background map to an archive.

        Parameters
        ----------
        archive
            Archive to write to.
        """
        result = BackgroundMapSerializationModel(subtracted=self._subtracted)
        for name, background in self.items():
            result.fields[name] = cast(
                FieldSerializationModel,
                archive.serialize_direct(f"fields/{name}", background.field.serialize),
            )
            result.descriptions[name] = background.description
        return result


@final
class BackgroundMapSerializationModel(ArchiveTree):
    """Serialization model for background maps."""

    SCHEMA_NAME: ClassVar[str] = "background_map"
    SCHEMA_VERSION: ClassVar[str] = "1.0.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    PUBLIC_TYPE: ClassVar[type] = BackgroundMap

    fields: dict[str, FieldSerializationModel] = pydantic.Field(
        default_factory=dict,
        description="Mapping from background model name to the model field itself.",
    )

    descriptions: dict[str, str] = pydantic.Field(
        default_factory=dict,
        description="Mapping from background model name to its description.",
    )

    subtracted: str | None = pydantic.Field(
        default=None,
        description="Name of the background that was subtracted, or None if no background was subtracted.",
    )

    def deserialize(self, archive: InputArchive[Any], **kwargs: Any) -> BackgroundMap:
        if kwargs:
            raise InvalidParameterError(f"Unrecognized parameters for BackgroundMap: {set(kwargs.keys())}.")
        return BackgroundMap(
            [
                Background(
                    name=name, field=field.deserialize(archive), description=self.descriptions.get(name, "")
                )
                for name, field in self.fields.items()
            ],
            subtracted=self.subtracted,
        )
