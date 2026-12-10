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

"""The `~tadpl.psfs.PointSpreadFunction` interface represents a model of how the image of
unresolved object is smeared out by some combination of atmosphere, optics,
and detector.

The interface and the implementations that do not need the LSST Science
Pipelines are defined in `tadpl.psfs`.  This package holds the ones that do.
"""

from ._legacy import *

# The names of the tadpl module are part of the interface of this one.
from tadpl.psfs import *
