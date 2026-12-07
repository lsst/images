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

"""Conversions between the types defined in tadpl and their `lsst.afw`
equivalents.

tadpl knows nothing about the LSST Science Pipelines, so the conversions that
its types need are functions in this package.  Importing this package adds
each of them to its class as a method, which is what makes
``Box.from_legacy(bbox)`` and ``image.to_legacy()`` work.

Type checkers cannot see methods that are added to a class at run time, so
code inside `lsst.images` calls the functions directly.

A function that becomes a method takes ``self`` or ``cls`` and carries the
docstring of that method, which does not describe that parameter.  numpydoc
expects a function outside a class to document all of its parameters, so
these functions are marked ``# numpydoc ignore=PR01``.
"""

from . import _attach
