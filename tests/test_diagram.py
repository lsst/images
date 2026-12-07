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

from click.testing import CliRunner

from lsst.images import VisitImageSerializationModel
from lsst.images.cells import CellCoaddSerializationModel
from lsst.images.cli import main
from lsst.images.diagram import (
    DEFAULT_LEAF_TYPES,
    build_graph,
    graph_from_file,
    make_policy,
    render,
)
from lsst.images.serialization import JsonRef
from lsst.images.tests import current_fixture_path

FIXTURE_DIR = Path(__file__).parent / "data" / "schemas"


def _invoke(runner: CliRunner, *args: str):
    """Return the Click result of invoking the diagram subcommand with args."""
    return runner.invoke(main, ["diagram", *args])


def test_visit_image_real_model() -> None:
    """Test that build_graph handles the real VisitImageSerializationModel
    correctly.
    """
    graph = build_graph(VisitImageSerializationModel[JsonRef])
    root = graph.nodes[graph.root]
    refs = {r.name: r for r in root.references}

    for expected in ("image", "mask", "variance", "sky_projection", "psf"):
        assert expected in refs

    psf_labels = {graph.nodes[t].label for t in refs["psf"].targets}
    assert len(psf_labels) >= 3
    assert refs["psf"].has_other

    assert "photometric_scaling" in refs
    field_labels = {graph.nodes[t].label for t in refs["photometric_scaling"].targets}
    assert "SumFieldSerializationModel" in field_labels


def test_cell_coadd_real_model() -> None:
    """Test that build_graph handles the real CellCoaddSerializationModel
    correctly.
    """
    graph = build_graph(CellCoaddSerializationModel[JsonRef])
    refs = {r.name: r for r in graph.nodes[graph.root].references}

    assert refs["noise_realizations"].cardinality == "list"
    assert refs["mask_fractions"].cardinality == "dict"


def test_public_names_relabel_real_model() -> None:
    """Test that public_names=True replaces serialization model names with
    their PUBLIC_TYPE labels.
    """
    graph = build_graph(
        VisitImageSerializationModel[JsonRef],
        policy=make_policy(public_names=True),
    )
    labels = {n.label for n in graph.nodes.values()}
    assert "VisitImage" in labels
    assert "SkyProjection" in labels
    assert "VisitImageSerializationModel[JsonRef]" not in labels
    assert "ApertureCorrectionMapSerializationModel" in labels


def test_public_names_collapse_matches_either_name() -> None:
    """Test that a collapse rule matches a model regardless of whether public
    or serialization name is used.
    """
    graph = build_graph(
        VisitImageSerializationModel[JsonRef],
        policy=make_policy(public_names=True, collapse=["Image"]),
    )
    image = next(n for n in graph.nodes.values() if n.label == "Image")
    assert image.collapsed


def test_hide_type_matches_public_name() -> None:
    """Test that hide_types matches a node by its public name when
    public_names=True.
    """
    model = VisitImageSerializationModel[JsonRef]
    graph = build_graph(model, policy=make_policy(public_names=True, hide_types=["Image"]))
    assert "Image" not in {n.label for n in graph.nodes.values()}


def test_default_collapses_asdf_helpers_in_real_model() -> None:
    """Test that DEFAULT_LEAF_TYPES are collapsed by default and expanding them
    reveals more nodes.
    """
    assert "ArrayReferenceModel" in DEFAULT_LEAF_TYPES
    model = VisitImageSerializationModel[JsonRef]
    default_graph = build_graph(model)
    array_node = next(n for n in default_graph.nodes.values() if n.label == "ArrayReferenceModel")
    assert array_node.collapsed
    expanded_graph = build_graph(model, policy=make_policy(expand_leaves=True))
    expanded_array = next(n for n in expanded_graph.nodes.values() if n.label == "ArrayReferenceModel")
    assert not expanded_array.collapsed
    assert len(expanded_graph.nodes) > len(default_graph.nodes)


def test_graph_from_file_collapses_psf() -> None:
    """Test that graph_from_file collapses a union PSF field to the concrete
    type stored in the file.
    """
    path = current_fixture_path(FIXTURE_DIR, "visit_image")
    graph = graph_from_file(str(path))
    assert graph.nodes[graph.root].label.startswith("VisitImageSerializationModel")
    refs = {r.name: r for r in graph.nodes[graph.root].references}
    psf_labels = {graph.nodes[t].label for t in refs["psf"].targets}
    assert psf_labels == {"GaussianPSFSerializationModel"}
    assert not refs["psf"].has_other


def test_mermaid_real_model_is_bracket_safe() -> None:
    """Test that the mermaid emitter escapes square brackets that would break
    the parser.
    """
    mermaid = render(build_graph(VisitImageSerializationModel[JsonRef]), "mermaid")
    stripped = mermaid.replace('["', "").replace('"]', "")
    assert "[" not in stripped
    assert "]" not in stripped
    assert "VisitImageSerializationModel~JsonRef~" in mermaid


def test_diagram_list() -> None:
    """Test that --list outputs known schema names."""
    runner = CliRunner()
    result = _invoke(runner, "--list")
    assert result.exit_code == 0, result.output
    assert "visit_image" in result.output
    assert "cell_coadd" in result.output


def test_diagram_model_default_mermaid() -> None:
    """Test that the diagram subcommand renders mermaid output with public
    class names by default.
    """
    runner = CliRunner()
    result = _invoke(runner, "visit-image")
    assert result.exit_code == 0, result.output
    assert "classDiagram" in result.output
    assert "VisitImage" in result.output
    assert "VisitImageSerializationModel" not in result.output


def test_diagram_serialization_names_flag() -> None:
    """Test that --serialization-names switches output to serialization model
    names.
    """
    runner = CliRunner()
    result = _invoke(runner, "visit-image", "--serialization-names")
    assert result.exit_code == 0, result.output
    assert "VisitImageSerializationModel" in result.output


def test_diagram_model_tree_and_dot_formats() -> None:
    """Test that --format tree and --format dot produce valid output for the
    cell-coadd model.
    """
    runner = CliRunner()
    tree = _invoke(runner, "cell-coadd", "--format", "tree")
    assert tree.exit_code == 0, tree.output
    assert "CellCoadd" in tree.output
    assert any(line.startswith(("├──", "└──")) for line in tree.output.splitlines())
    dot = _invoke(runner, "cell-coadd", "--format", "dot")
    assert dot.exit_code == 0, dot.output
    assert dot.output.lstrip().startswith("digraph")


def test_diagram_model_and_file_are_mutually_exclusive() -> None:
    """Test that passing both a model name and --from-file produces a non-zero
    exit code.
    """
    runner = CliRunner()
    fixture = str(current_fixture_path(FIXTURE_DIR, "visit_image"))
    assert _invoke(runner, "visit-image", "--from-file", fixture).exit_code != 0
    assert _invoke(runner).exit_code != 0


def test_diagram_from_file_collapses_psf() -> None:
    """Test that --from-file collapses the PSF to the concrete type stored in
    the JSON file.
    """
    runner = CliRunner()
    fixture = str(current_fixture_path(FIXTURE_DIR, "visit_image"))
    result = _invoke(runner, "--from-file", fixture, "--format", "tree")
    assert result.exit_code == 0, result.output
    assert "GaussianPointSpreadFunction" in result.output


def test_diagram_output_to_file(tmp_path: Path) -> None:
    """Test that -o writes the diagram to the specified file."""
    runner = CliRunner()
    out = str(tmp_path / "diagram.mmd")
    result = _invoke(runner, "visit-image", "-o", out)
    assert result.exit_code == 0, result.output
    with open(out) as f:
        assert "classDiagram" in f.read()


def test_diagram_scalars_hidden_by_default() -> None:
    """Test that scalar fields are hidden by default but all-scalar leaf models
    still appear.
    """
    runner = CliRunner()
    result = _invoke(runner, "visit-image", "--format", "tree")
    assert result.exit_code == 0, result.output
    assert "schema_version" not in result.output
    assert "can_see_sky" not in result.output
    assert "ObservationInfo" in result.output
    assert "ObservationSummaryStats" in result.output


def test_diagram_attributes_flag_shows_scalars() -> None:
    """Test that --attributes causes scalar fields to appear in the tree
    output.
    """
    runner = CliRunner()
    result = _invoke(runner, "visit-image", "--format", "tree", "--attributes")
    assert result.exit_code == 0, result.output
    assert "schema_version" in result.output


def test_diagram_hide_field_clips_edges() -> None:
    """Test that --hide-field removes the named edge and any type only
    reachable through it.
    """
    runner = CliRunner()
    full = _invoke(runner, "cell-coadd", "--format", "tree").output
    assert "ArrayReferenceQuantityModel" in full
    assert "data (one of)" in full

    clipped = _invoke(runner, "cell-coadd", "--format", "tree", "--hide-field", "data").output
    assert "data (one of)" not in clipped
    assert "ArrayReferenceQuantityModel" not in clipped


def test_diagram_hide_type_removes_type() -> None:
    """Test that --hide-type removes the named type from the tree output."""
    runner = CliRunner()
    full = _invoke(runner, "cell-coadd", "--format", "tree").output
    assert "TableModel" in full
    clipped = _invoke(runner, "cell-coadd", "--format", "tree", "--hide-type", "TableModel").output
    assert "TableModel" not in clipped


def test_diagram_expand_leaves_changes_output() -> None:
    """Test that --expand-leaves produces more output lines than the default
    collapsed view.
    """
    runner = CliRunner()
    default = _invoke(runner, "visit-image", "--format", "tree", "--attributes").output
    expanded = _invoke(runner, "visit-image", "--format", "tree", "--attributes", "--expand-leaves").output
    assert len(expanded.splitlines()) > len(default.splitlines())
