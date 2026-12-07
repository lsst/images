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

"""Fields are 2-d parametric functions used to represent some property of an
image, like a background model or a spatially-varying aperture correction.

The field types themselves are defined in `tadpl.fields`.  This package holds
the functions that make a field from an `lsst.afw` object.
"""

from .._legacy_methods.fields._concrete import *

# The names of the tadpl module are part of the interface of this one.
from tadpl.fields import *
