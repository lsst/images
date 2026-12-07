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

__all__ = ("get_commands",)

import click

from ..tests.extract_legacy_test_data import extract_test_data
from ..tests.extract_obs_info_test_data import extract_obs_info_test_data
from ..tests.verify_rewrite import verify_rewrite
from ._convert import convert


def get_commands() -> list[click.Command]:
    """Return the commands this package adds to ``tadpl-admin``.

    This is registered as an entry point in the ``tadpl.cli`` group.
    """
    return [convert, extract_test_data, extract_obs_info_test_data, verify_rewrite]
