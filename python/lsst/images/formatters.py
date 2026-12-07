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

"""The butler formatter, as defined in `tadpl.formatters`.

Datastore records hold the full name of the formatter class that wrote each
dataset, so the name `lsst.images.formatters.GenericFormatter` has to stay
importable for as long as datasets written under it exist.
"""

__all__ = ("GenericFormatter",)

from tadpl.formatters import GenericFormatter
