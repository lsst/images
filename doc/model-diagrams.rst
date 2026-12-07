.. _lsst.images-model-diagrams:

###############
Model diagrams
###############

The ``tadpl-admin diagram`` subcommand renders the composition layout of a serialization model: which model nests which sub-models, where unions branch, and which fields are lists or mappings.
:external+tadpl:ref:`tadpl-model-diagrams` describes the subcommand, its output formats and the options that control how much detail is shown.
This page shows it applied to the data products of ``lsst.images``.

With ``lsst.images`` installed, its schemas can be named like any other:

.. code-block:: bash

   tadpl-admin diagram visit-image                       # Mermaid (default)
   tadpl-admin diagram cell-coadd --format dot | dot -Tsvg -o coadd.svg

A diagram made from a file follows the values that are actually stored, so it collapses each union to the member that is present.
A ``VisitImage`` whose abstract diagram shows the PSF as ``Piff | PSFEx | Gaussian | …`` resolves, for a file with a Gaussian PSF, to:

.. code-block:: bash

   tadpl-admin diagram --from-file visit_image.json --format tree

.. code-block:: text

   VisitImage
   ├── image: Image
   │   └── data: InlineArrayQuantityModel
   ├── psf: GaussianPointSpreadFunction
   ├── obs_info: ObservationInfo
   ├── summary_stats: ObservationSummaryStats
   └── ...

Here is an example diagram made from a Data Preview 2 visit image from the command:

.. code-block:: bash

   tadpl-admin diagram --from-file dp2-visit.fits --hide-field data --collapse ButlerInfo --collapse Transform --hide-type TableModel --format mermaid --collapse Amplifier --collapse DetectorAttributes

.. mermaid::

   classDiagram
  class VisitImage["VisitImage"] {
  }
  class Image["Image"] {
  }
  class Mask["Mask"] {
  }
  class SkyProjection["SkyProjection"] {
  }
  class Transform["Transform"] {
  }
  class PiffWrapper["PiffWrapper"] {
  }
  class PiffObjectModel["PiffObjectModel"] {
  }
  class GalSimPixelScaleModel["GalSimPixelScaleModel"] {
  }
  class PiffTableModel["PiffTableModel"] {
  }
  class MinimalStar["MinimalStar"] {
  }
  class ObservationInfo["ObservationInfo"] {
  }
  class ObservationSummaryStats["ObservationSummaryStats"] {
  }
  class Detector["Detector"] {
  }
  class DetectorAttributes["DetectorAttributes"] {
  }
  class Amplifier["Amplifier"] {
  }
  class CameraFrameSet["CameraFrameSet"] {
  }
  class ApertureCorrectionMapSerializationModel["ApertureCorrectionMapSerializationModel"] {
  }
  class ChebyshevField["ChebyshevField"] {
  }
  class RegionSerializationModel["RegionSerializationModel"] {
  }
  class BackgroundMap["BackgroundMap"] {
  }
  VisitImage --> Image : image
  VisitImage --> Mask : mask
  VisitImage --> Image : variance
  VisitImage --> SkyProjection : sky_projection
  VisitImage --> PiffWrapper : psf
  VisitImage --> ObservationInfo : obs_info
  VisitImage --> ObservationSummaryStats : summary_stats
  VisitImage --> Detector : detector
  VisitImage --> ApertureCorrectionMapSerializationModel : aperture_corrections
  VisitImage --> RegionSerializationModel : bounds
  VisitImage --> BackgroundMap : backgrounds
  SkyProjection --> Transform : pixel_to_sky
  SkyProjection --> Transform : fits_approximation
  PiffWrapper --> PiffObjectModel : piff
  PiffWrapper --> MinimalStar : stars*
  PiffObjectModel --> GalSimPixelScaleModel : wcs+
  PiffObjectModel --> PiffTableModel : tables+
  PiffObjectModel --> PiffObjectModel : objects+
  Detector --> DetectorAttributes : attributes
  Detector --> Amplifier : amplifiers*
  Detector --> CameraFrameSet : frames
  ApertureCorrectionMapSerializationModel --> ChebyshevField : fields+

The same diagrams can be made from Python with `tadpl.diagram`:

.. code-block:: python

   from tadpl.diagram import build_graph, render
   from tadpl.serialization._asdf_utils import ArrayReferenceModel

   from lsst.images import VisitImageSerializationModel

   graph = build_graph(VisitImageSerializationModel[ArrayReferenceModel])
   print(render(graph, "mermaid"))
