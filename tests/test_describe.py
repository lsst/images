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

from pathlib import Path

from lsst.images._observation_summary_stats import ObservationSummaryStats
from lsst.images.serialization import read_archive
from lsst.images.tests import current_fixture_path

FIXTURE_DIR = Path(__file__).parent / "data" / "schemas"


def test_visit_image_describe_nested() -> None:
    """A deserialized VisitImage produces a nested report with WCS corners."""
    path = current_fixture_path(FIXTURE_DIR, "visit_image")
    visit_image = read_archive(path)
    report = visit_image.describe()
    assert report.type_name == "VisitImage"
    # Components appear as children.
    assert "image" in report.children
    assert "mask" in report.children
    assert "sky_projection" in report.children
    # The sky_projection child received the container bbox, so it has corners.
    sky = report.children["sky_projection"]
    assert any(t.title == "Corners" for t in sky.tables)
    # Rich and HTML renderers run without error.
    assert isinstance(report._repr_html_(), str)
    report.__rich__()


def test_composite_report_deduplicates_bbox_and_sky_projection() -> None:
    """Composite reports show bbox and sky_projection once, not per
    component.
    """
    path = current_fixture_path(FIXTURE_DIR, "visit_image")
    report = read_archive(path).describe()

    # The composite carries exactly one top-level bbox field and one
    # top-level sky_projection child.
    assert sum(1 for f in report.fields if f.label == "bbox") == 1
    assert "sky_projection" in report.children

    # The image/mask/variance children no longer repeat the shared geometry.
    for name in ("image", "mask", "variance"):
        child = report.children[name]
        assert not any(f.label == "bbox" for f in child.fields), name
        assert "sky_projection" not in child.children, name


def test_composite_detail_propagates_to_mask_counts() -> None:
    """describe(detail=True) on a composite reaches the nested mask counts."""
    path = current_fixture_path(FIXTURE_DIR, "visit_image")
    visit_image = read_archive(path)

    # Cheap composite report: mask schema table has no counts column.
    plain = visit_image.describe().children["mask"].children["schema"]
    plain_table = next(t for t in plain.tables if t.title == "Mask planes")
    assert "Set pixels" not in plain_table.columns

    # Detailed composite report: the nested mask schema gains the counts
    # column.
    detailed = visit_image.describe(detail=True).children["mask"].children["schema"]
    table = next(t for t in detailed.tables if t.title == "Mask planes")
    assert table.columns[-1] == "Set pixels"


def test_summary_stats_corners_excluded_on_request() -> None:
    """Excluding "corners" drops the sky corners but not the count."""
    stats = ObservationSummaryStats(
        psfSigma=2.5,
        raCorners=(1.0, 2.0, 3.0, 4.0),
        decCorners=(-1.0, -2.0, -3.0, -4.0),
    )
    full = stats.describe()
    labels = {field.label for field in full.fields}
    assert {"raCorners", "decCorners"} <= labels
    trimmed = stats.describe(exclude=["corners"])
    assert not {"raCorners", "decCorners"} & {field.label for field in trimmed.fields}
    # The count covers what is set, not what was rendered, so it must not move.
    assert trimmed.summary == full.summary
    # Nothing else is dropped.
    assert trimmed.value_groups == full.value_groups
