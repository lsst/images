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

"""The butler formatter for the types of this package and of `tadpl`."""

from __future__ import annotations

__all__ = ("GenericFormatter",)

from typing import Any

import tadpl.formatters
from tadpl import Box

from lsst.daf.butler.datastore.cache_manager import AbstractDatastoreCacheManager


class GenericFormatter(tadpl.formatters.GenericFormatter):
    """Butler formatter for any `tadpl` type that also takes `lsst.afw`
    types as read parameters.

    Notes
    -----
    A ``bbox`` read parameter that is not a `tadpl.Box` is converted with
    `tadpl.Box.from_legacy`, so a caller can pass an `lsst.geom.Box2I`.
    Everything else is done by `tadpl.formatters.GenericFormatter`.
    """

    def read(
        self,
        component: str | None = None,
        expected_size: int = -1,
        cache_manager: AbstractDatastoreCacheManager | None = None,
    ) -> Any:
        # Docstring inherited.
        if (parameters := self.file_descriptor.parameters) is not None:
            self._coerce_legacy_bboxes(parameters)
        return super().read(component, expected_size, cache_manager)

    @staticmethod
    def _coerce_legacy_bboxes(parameters: dict[str, Any]) -> dict[str, Any]:
        """Modify a parameters dictionary in place by calling
        `tadpl.Box.from_legacy` on the values associated with any 'bbox'
        keys that are not already `tadpl.Box` instances.
        """
        for k, v in parameters.items():
            if k == "bbox" and not isinstance(v, Box):
                v = Box.from_legacy(v)
                parameters[k] = v
        return parameters
