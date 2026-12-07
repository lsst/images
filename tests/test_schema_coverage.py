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
"""The fixture coverage reporter, run over the fixtures in this repository.

The checks assert structure that stays true as the tree grows, never counts,
so a new model or a new fixture variant cannot turn these into failures.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tadpl.tests import schema_coverage

FIXTURE_DIR = Path(__file__).parent / "data" / "schemas"

PACKAGE = "lsst.images"
"""The package whose schemas the fixtures in this repository belong to."""


def test_committed_tree_credits_a_sub_schema_from_a_container() -> None:
    """Verify the real fixture tree exercises cross-container attribution.

    Asserted structurally rather than by count: some schema in the committed
    tree is credited by a fixture that is not its own, which is what the
    aggregation exists to capture.
    """
    report = schema_coverage(FIXTURE_DIR, package=PACKAGE)
    borrowed = {
        coverage.name: sorted(coverage.sources)
        for coverage in report.schemas.values()
        if any(not source.startswith(f"{coverage.name}-") for source in coverage.sources)
    }
    assert borrowed, "no schema is credited by a container's fixture"


@pytest.mark.parametrize("schema", ["cell_coadd", "visit_image"])
def test_committed_composites_report_their_sub_schema_positions(schema: str) -> None:
    """Verify a real composite reports positions it actually holds."""
    report = schema_coverage(FIXTURE_DIR, package=PACKAGE)
    (coverage,) = [c for c in report.schemas.values() if c.name == schema]
    assert coverage.positions
    assert any(position.reached for position in coverage.positions)
