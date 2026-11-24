.. py:currentmodule:: tadpl

.. _guide-for-afw-users:

For `lsst.afw` Users
====================

The `lsst.images` and `tadpl` packages are heavily inspired by (and are intended to partially supersede) the `lsst.afw` and `lsst.geom` packages.
The general-purpose types, such as images, masks, boxes and sky projections, are defined in `tadpl`, and the Rubin data products built from them are defined in `lsst.images`.
Most of these types have a direct counterpart in `lsst.afw`, with bidirectional conversions between them (generally called ``to_legacy`` or ``from_legacy``, sometimes with additional suffixes).
The conversions are methods of the types themselves, and they can only be used where `lsst.afw` and the rest of the LSST Science Pipelines can be imported.
Despite these conceptual similarities, the interfaces are often quite different in detail, generally because this is an opportunity to make interface improvements that are now difficult to make in `lsst.afw` or `lsst.geom`.

Geometry
--------

``lsst.geom.Point*``, `lsst.geom.Extent*`, and Coordinate Ordering
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. rst-class:: table-sm

.. table::
   :widths: 18 12 70

   +----------------------+-----------------+-----------------------------+
   | ``lsst.geom`` type   | `tadpl`         | Conversions                 |
   |                      | equivalent      |                             |
   +======================+=================+=============================+
   | `~lsst.geom.Point2I` | `XY`\ [`int`]   | `~XY.to_legacy_int_point`   |
   +                      +-----------------+-----------------------------+
   |                      | `YX`\ [`int`]   | `~YX.to_legacy_int_point`   |
   +----------------------+-----------------+-----------------------------+
   | `~lsst.geom.Point2D` | `XY`\ [`float`] | `~XY.to_legacy_float_point` |
   +                      +-----------------+-----------------------------+
   |                      | `YX`\ [`float`] | `~YX.to_legacy_float_point` |
   +----------------------+-----------------+-----------------------------+
   | `~lsst.geom.Extent2I`| `XY`\ [`int`]   | `~XY.to_legacy_int_extent`  |
   +                      +-----------------+-----------------------------+
   |                      | `YX`\ [`int`]   | `~YX.to_legacy_int_extent`  |
   +----------------------+-----------------+-----------------------------+
   | `~lsst.geom.Extent2D`| `XY`\ [`float`] | `~XY.to_legacy_float_extent`|
   +                      +-----------------+-----------------------------+
   |                      | `YX`\ [`float`] | `~YX.to_legacy_float_extent`|
   +----------------------+-----------------+-----------------------------+

There are no true point or extent types in `tadpl`.
The philosophy is instead that we will usually want to operate on pairs of *arrays* of points, and hence the focus is on vectorized, ``ufunc``-like interfaces that take ``x`` and ``y`` arguments.

Because of the ubiquity of both ``(x, y)`` ordering and ``(y, x)`` ordering in Astropy, NumPy, and other libraries we interoperate with, `tadpl` does *not* impose a uniform consistent order for such pairs across all interfaces.
Instead, pairs of ``x`` and ``y`` arguments are almost always keyword-only, and functions that return coordinate pairs (or pairs of coordinate arrays) use the `XY` or `YX` named tuples, which should generally be unpacked via their ``x`` and ``y`` attributes but are still formally `tuple` objects, for cases (e.g. shapes of arrays) where a `tuple` is needed.

.. note::

   `XY` and `YX` are tuples, so their ``+`` and ``*`` operators correspond to the `collections.abc.Sequence` definitions (concatenation and duplication).
   They are *not* point-like types with point-like operators, even though they are the closest thing `tadpl` has to a point type.

Conversions from ``lsst.geom`` points and extents are not provided, because most `tadpl` signatures accept ``x`` and ``y`` kwargs rather than `XY` or `YX`.


Intervals, Boxes, and Polygons
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. rst-class:: table-sm

.. list-table::
   :header-rows: 1
   :widths: 16 18 30

   * - ``lsst.geom`` / ``lsst.afw.geom`` type
     - `tadpl` equivalent
     - Conversions
   * - `~lsst.geom.IntervalI`
     - `Interval`
     - `~Interval.to_legacy` / `~Interval.from_legacy`
   * - `~lsst.geom.Box2I`
     - `Box`
     - `~Box.to_legacy` / `~Box.from_legacy`
   * - `~lsst.geom.Box2D`, `~lsst.geom.IntervalD`
     - `Polygon`
     - `~Polygon.to_legacy` / `~Polygon.from_legacy`
   * - `~lsst.geom.Angle`, `~lsst.sphgeom.Angle` (``lsst.sphgeom``)
     - `~astropy.units.Quantity` (``astropy.units``)
     - —
   * - `~lsst.geom.SpherePoint`, `~lsst.sphgeom.LonLat` (``lsst.sphgeom``)
     - `~astropy.coordinates.SkyCoord` (``astropy.coordinates``)
     - —
   * - `~lsst.afw.geom.Polygon`
     - `Polygon` / `Region`
     - `~Polygon.to_legacy` / `~Polygon.from_legacy`

Notes and Caveats
"""""""""""""""""

- The ``begin`` / ``end`` (half-exclusive) attributes of `Interval` and `Box` have been renamed to ``start`` / ``stop`` (Python convention, e.g. `slice` and `range`).
  The ``min`` / ``max`` (inclusive pixel-center bounds) are unchanged.

- As in `lsst.geom.IntervalI` and `lsst.geom.Box2I`, `Interval.min` and `Interval.max` are the inclusive bounds, which are integers that correspond to the *centers* of the outermost pixels included in the interval; this means the interval size is actually ``1 + max - min``, and floating point coordinates between ``min - 0.5`` and ``max + 0.5`` are actually included in the interval.

- `Box` is **immutable**.

- `Box.min`, `Box.max`, `Box.start`, and `Box.stop` all return `YX` tuples, for consistency with `Box.shape`.

- There is no dedicated floating-point box class; use `Polygon` instead.

- `Region` is the more general base class of `Polygon` representing arbitrary sets of polygons (with holes) in a Euclidean (e.g. pixel) coordinate system.

- `Box` and `Region` (and by extension, `Polygon`) all satisfy the `Bounds` `~typing.Protocol`, allowing them to be attached to various objects (e.g. `~psfs.PointSpreadFunction`, `Transform`) to specify the region where those objects are valid.
  The `Bounds` system is not yet fully implemented in `tadpl`, but the goal is to provide consistent control options (e.g. raise, warn, extrapolate) for handling out-of-bounds positions across the library.

Ellipses
^^^^^^^^

The many types in `lsst.afw.geom.ellipses` map to `Ellipse`, though the latter doesn't cover quite as many parameterizations of complex ellipticity.
Instead of using different types for different parameterizations, the initial parameterization for `Ellipse` is set by the constructor keyword arguments or factory method, and then other parameterizations are computed and remembered as needed.
`tadpl` also has an `EllipseArray` type, which can be used to do vectorized conversions of array parameters.
``to_legacy`` and ``from_legacy`` conversions between `Ellipse` and `lsst.afw.geom.ellipses.Quadrupole` are not provided.

Coordinate Systems and Transforms
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. rst-class:: table-sm

.. list-table::
   :header-rows: 1
   :widths: 16 18 30

   * - ``lsst.geom`` / ``lsst.afw.geom`` type
     - `tadpl` equivalent
     - Conversions
   * - `~lsst.afw.geom.SkyWcs`
     - `SkyProjection`
     - `~SkyProjection.to_legacy` / `~SkyProjection.from_legacy`
   * - `~lsst.afw.geom.TransformPoint2ToPoint2` (etc)
     - `Transform`
     - `~Transform.to_legacy` / `~Transform.from_legacy`

Notes and Caveats
"""""""""""""""""

- Both `~lsst.afw.geom.SkyWcs` and `SkyProjection` can carry a FITS approximation if they are not directly FITS-compatible.

- `SkyProjection` and `Transform` differ from their `lsst.afw.geom` counterparts in that they can identify the frames they transform between (e.g. the pixels of a particular ``{visit, detector}`` and the ICRS sky), via an object that satisfies the `Frame` `~typing.Protocol`.
  This additional information needs to be provided when creating a `tadpl` type from an `lsst.afw.geom` one (e.g. via `SkyProjection.from_legacy`).

Images
------

`lsst.afw.image.Image`, `~lsst.afw.image.Mask`, and `~lsst.afw.image.MaskedImage` all have direct counterparts in `tadpl`, described in :ref:`for-afw-users-general-images`.

There is no single `lsst.images` type that maps to `lsst.afw.image.Exposure`; see :ref:`for-afw-users-single-visit-images` or :ref:`for-afw-users-coadd-images`.

.. _for-afw-users-general-images:

General Images
^^^^^^^^^^^^^^

.. rst-class:: table-sm

.. list-table::
   :header-rows: 1
   :widths: 16 18 30

   * - ``lsst.afw.image`` type
     - `tadpl` equivalent
     - Conversions
   * - `~lsst.afw.image.Image`
     - `Image`
     - `~Image.to_legacy` / `~Image.from_legacy`
   * - `~lsst.afw.image.Mask`
     - `Mask`
     - `~Mask.to_legacy` / `~Mask.from_legacy`
   * - `~lsst.afw.image.MaskedImage`
     - `MaskedImage`
     - `~MaskedImage.to_legacy` / `~MaskedImage.from_legacy`

Notes and Caveats
"""""""""""""""""

- All image-like objects in `tadpl` inherit from `GeneralizedImage`, which allows any number of image planes that correspond to a single (optional) `SkyProjection` and bounding `Box`.

- Pixel indexing conventions in the two libraries are the same: the center of the lower-left pixel of most images is ``(0, 0)`` (and always a pair of integers).

- `Image`, `Mask`, and `MaskedImage` can optionally hold a `SkyProjection`, flexible metadata, and (except `Mask`) ``astropy.units`` units, while the corresponding `lsst.afw.image` types cannot.

- The default `Mask` backing array is 3-d `numpy.uint8` with shape ``(height, width, N)``, where ``N`` can change depending on the number of mask planes (which is fully dynamic).

- Mask has no global state.
  A separate `MaskSchema` manages shared plane definitions.

- Prefer `Mask.get`, `Mask.set`, and `Mask.clear` for manipulating masks in most cases for readability, but low-level bitwise operations on the array can be much faster in certain cases.

- `Mask.from_legacy` and `Mask.to_legacy` take a ``plane_map`` from legacy plane name to `MaskPlane`.
  The ``get_legacy_*_mask_planes`` functions return the maps for standard data products, and conversions from legacy guess one when none is given:

  - `get_legacy_visit_image_mask_planes`
  - `get_legacy_difference_image_mask_planes`
  - `get_legacy_template_mask_planes`
  - `get_legacy_optional_mask_planes`

Attributes and Operations
"""""""""""""""""""""""""

.. rst-class:: table-sm

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - ``lsst.afw.image`` method/attribute
     - `tadpl` equivalent
     - Notes and caveats
   * - ``.image`` / ``.getImage()``
     - `.image <MaskedImage.image>`
     - Returns an `Image` object. Access pixel data as a ``numpy.ndarray`` via
       ``.image.array`` (or ``.array`` directly on a plain `Image`).
   * - ``.mask`` / ``.getMask()``
     - `.mask <MaskedImage.mask>`
     - Returns a `Mask` object.
   * - ``.variance`` / ``.getVariance()``
     - `.variance <MaskedImage.variance>`
     - Returns an `Image` whose ``.array`` is the variance plane.
   * - ``.metadata`` / ``.getMetadata()``
     - `.metadata <MaskedImage.metadata>`
     - Returns a `MetadataView` combining the image's native metadata with metadata
       carried in from an external source, instead of ``lsst.daf.base.PropertyList``.
       Header cards read from a legacy file are available read-only through
       `MetadataView.external`.
   * - ``.wcs`` / ``.getWcs()``
     - `.sky_projection <MaskedImage.sky_projection>`
     - Returns a `SkyProjection` instead of ``lsst.afw.geom.SkyWcs``.
       `SkyProjection` can identify the frames it transforms between.
   * - ``xy0`` / ``.getXY0()`` / ``.setXY0()``
     - `.yx0 <MaskedImage.yx0>`
     - **Axis order is reversed**: ``xy0`` → ``yx0``, returning a `YX` named tuple
       ``(y, x)`` consistent with NumPy ``(row, col)`` convention.
   * - ``.getBBox()``
     - `.bbox <MaskedImage.bbox>`
     - Returns a `Box` instead of ``lsst.geom.Box2I``.
       `Box` is **immutable**.
   * - ``.getDimensions()``
     - `.bbox.shape <Box.shape>`
     - Returns a `YX` named tuple ``(height, width)`` consistent with NumPy convention.
   * - ``.getWidth()`` / ``.getHeight()``
     - `.bbox.shape.x <YX.x>` / `.bbox.shape.y <YX.y>`
     - Access the ``x`` (width) or ``y`` (height) attribute on the `YX` shape tuple.
   * - ``PARENT``
     - Default / `.absolute <GeneralizedImage.absolute>`
     - The offset-aware PARENT coordinate system is used by default everywhere in
       `tadpl`. Access it explicitly via the `GeneralizedImage.absolute`
       slicing proxy. As in `lsst.afw.image`, underlying `numpy.ndarray` view attributes do not know about
       this offset, and instead operate in what is called the `lsst.afw.image.LOCAL`
       coordinate system in `lsst.afw`.
   * - ``LOCAL``
     - `.local <GeneralizedImage.local>`
     - The origin-zero LOCAL coordinate system is accessed via the
       `GeneralizedImage.local` slicing proxy.
   * - Slice with `lsst.geom.Box2I` in PARENT coords
     - `.absolute[box] <GeneralizedImage.absolute>`
     - Use the `GeneralizedImage.absolute` proxy to slice in absolute (offset-aware)
       pixel coordinates. This is also the default indexing mode.
   * - Slice with `lsst.geom.Box2I` in LOCAL coords
     - `.local[box] <GeneralizedImage.local>`
     - Use the `GeneralizedImage.local` proxy to slice in local (origin-zero) pixel
       coordinates.
   * - ``.getCutout()``
     - `.bbox_from_sky_circle() <MaskedImage.bbox_from_sky_circle>`
     - Returns a `Box`, which can then be used to slice the image. For example:

       .. code-block:: python

          from astropy.coordinates import SkyCoord
          from astropy import units as u
          center = SkyCoord(ra=ra, dec=dec, unit="deg")
          box = image.bbox_from_sky_circle(center, 60 * u.arcsec)
          cutout = image[box]

.. _for-afw-users-single-visit-images:

Single-Visit Images
^^^^^^^^^^^^^^^^^^^

.. py:currentmodule:: lsst.images

When used to represent a calibrated single-visit, single-detector image, `lsst.afw.image.Exposure` corresponds to `VisitImage` or `DifferenceImage`, which are subclasses of `~tadpl.MaskedImage`.

.. rst-class:: table-sm

.. list-table::
   :header-rows: 1
   :widths: 16 18 30

   * - ``lsst.afw.image`` type
     - `lsst.images` equivalent
     - Conversions
   * - `~lsst.afw.image.Exposure`
     - `VisitImage`
     - `~VisitImage.to_legacy` / `~VisitImage.from_legacy`
   * - `~lsst.afw.image.Exposure`
     - `DifferenceImage`
     - `~DifferenceImage.to_legacy` / `~DifferenceImage.from_legacy`

Attributes and Operations
"""""""""""""""""""""""""

.. rst-class:: table-sm

.. list-table::
   :header-rows: 1
   :widths: 20 20 40

   * - ``lsst.afw.image`` method/attribute
     - `lsst.images` equivalent
     - Notes and caveats
   * - ``.psf`` / ``.getPsf()``
     - `.psf <VisitImage.psf>`
     - Returns a `psfs.PointSpreadFunction <tadpl.psfs.PointSpreadFunction>` instead of ``lsst.afw.detection.Psf``.
       A position must always be supplied when evaluating the PSF.
   * - ``.photoCalib`` / ``.getPhotoCalib()``
     - `.photometric_scaling <VisitImage.photometric_scaling>`
     - Returns a `fields.BaseField <tadpl.fields.BaseField>` (a spatially variable scalar field) instead of
       ``lsst.afw.image.PhotoCalib``.
   * - ``.visitInfo`` / ``.getVisitInfo()``
     - `.obs_info <VisitImage.obs_info>`
     - Returns an ``astro_metadata_translator.ObservationInfo`` instead of
       ``lsst.afw.image.VisitInfo``.
   * - ``.summaryStats`` / ``.getSummaryStats()``
     - `.summary_stats <VisitImage.summary_stats>`
     - Returns an `ObservationSummaryStats` instead of
       ``lsst.afw.image.ExposureSummaryStats``.
   * - ``.detector`` / ``.getDetector()``
     - `.detector <VisitImage.detector>`
     - Returns a `cameras.Detector` instead of ``lsst.afw.cameraGeom.Detector``.
       `cameras.Detector` is mutable (no builder pattern needed).
   * - ``.apCorrMap`` / ``.getApCorrMap()``
     - `.aperture_corrections <VisitImage.aperture_corrections>`
     - Returns a ``dict`` of `fields.BaseField <tadpl.fields.BaseField>` objects instead of
       ``lsst.afw.image.ApCorrMap``.
   * - ``.validPolygon`` / ``.getValidPolygon()``
     - `.bounds <VisitImage.bounds>`
     - Returns any `~tadpl.Bounds` implementation (typically `~tadpl.Polygon`) instead of
       ``lsst.afw.geom.Polygon``.
   * - Backgrounds (saved separately from ``ExposureF``)
     - `.backgrounds <VisitImage.backgrounds>`
     - `VisitImage` can hold one or more background models as `fields.BaseField <tadpl.fields.BaseField>` objects
       directly on the image object.

.. _for-afw-users-coadd-images:

Coadd Images
^^^^^^^^^^^^

.. rst-class:: table-sm

.. list-table::
   :header-rows: 1
   :widths: 16 18 30

   * - `lsst.afw` / ``lsst.cell_coadds`` type
     - `cells.CellCoadd` equivalent
     - Conversions
   * - `~lsst.afw.image.Exposure`
     - `cells.CellCoadd`
     - `~cells.CellCoadd.to_legacy` / `~cells.CellCoadd.from_legacy_lazy_coadd`
   * - `~lsst.cell_coadds.StitchedCoadd`
     - `cells.CellCoadd`
     - —
   * - `~lsst.cell_coadds.MultipleCellCoadd`
     - `cells.CellCoadd`
     - `~cells.CellCoadd.to_legacy_cell_coadd` /
       `~cells.CellCoadd.from_legacy_cell_coadd`

Notes and Caveats
"""""""""""""""""

Coadded images can be represented outside of `lsst.images` by any of the following three types:

- `lsst.afw.image.Exposure`: traditional coadds (including templates) with `lsst.meas.extensions.CoaddPsf` that are evaluated by warping and coadding per-visit PSFs on-the-fly, as well as post-detection deep cell-based coadds (for compatibility with most coadd measurement tasks).

- `lsst.cell_coadds.MultipleCellCoadd`: the immediate result of building a cell-based coadd.

- `lsst.cell_coadds.StitchedCoadd`: an intermediate object that keeps all of the extra information in a cell-based coadd while having traditional full-patch arrays for the image planes and mask, but does not have any I/O support.

The `cells.CellCoadd` most closely resembles `~lsst.cell_coadds.StitchedCoadd`; it inherits from `~tadpl.MaskedImage` and hence has full-array image and mask planes, but its PSF model, bounds, and provenance data structures are explicitly cell-based.
It can fully represent a `~lsst.cell_coadds.MultipleCellCoadd` or `~lsst.cell_coadds.StitchedCoadd` when the skymap has no cell overlap regions, and will also typically hold the additional mask information (e.g. the ``DETECTED`` plane) and background offset held by downstream `lsst.afw.image.Exposure` datasets.

Because image subtraction templates are now Rubin's only traditional coadd data product, but the spatial variation of those coadd PSFs is not used by the image subtraction pipeline (the difference kernel is fit directly to the pixels of both images), we also convert these to the `~cells.CellCoadd` data structure by approximating their PSFs as cell-based, i.e. evaluating the `~lsst.meas.algorithms.CoaddPsf` model at the centers of cells.
This is roughly equivalent to a procedure that builds templates as "edgy" cell coadds, in which visit-cell combinations that do not wholly overlap a cell are nevertheless included in the coadd (which is what we may do in the future, when `lsst.images` types are used as direct pipeline outputs).

Attributes and Operations
"""""""""""""""""""""""""

.. rst-class:: table-sm

.. list-table::
   :header-rows: 1
   :widths: 20 20 40

   * - ``lsst.afw`` / ``lsst.cell_coadds`` attributes
     - `cells.CellCoadd` equivalent
     - Notes and caveats
   * - ``.psf`` / ``.getPsf()``
     - `.psf <cells.CellCoadd.psf>`
     - Returns a `~cells.CellPointSpreadFunction` instead of ``lsst.afw.detection.Psf``.
   * - ``.apCorrMap`` / ``.getApCorrMap()``
     - `.aperture_corrections <cells.CellCoadd.aperture_corrections>`
     - Returns a ``dict`` of `cells.CellField` objects (whose values may be `None` when a name has no usable value in any cell) instead of `lsst.afw.image.ApCorrMap`.
   * - ``.info.getCoaddInputs()``
     - `.provenance <cells.CellCoadd.provenance>`
     - Returns a `~cells.CoaddProvenance` instead of ``lsst.afw.image.CoaddInputs``.
   * - ``validPolygon`` / per-cell validity (``MultipleCellCoadd``)
     - `.bounds <cells.CellCoadd.bounds>`
     - Returns a `~tadpl.cells.CellGridBounds` that records which cells have data, rather than a single polygon.

Cell coadds can also store one or more background models (`~cells.CellCoadd.backgrounds`), which have to be saved separately from `lsst.afw.image.Exposure`.

Image Characterization Objects
------------------------------

BoundedFields and Backgrounds
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. py:currentmodule:: tadpl

.. rst-class:: table-sm

.. list-table::
   :header-rows: 1
   :widths: 16 18 30

   * - ``lsst.afw`` type
     - `tadpl` / `lsst.images` type
     - Conversions
   * - `~lsst.afw.math.BoundedField`
     - `fields.BaseField`
     - `~fields.BaseField.to_legacy` / `fields.field_from_legacy`
   * - `~lsst.afw.math.ChebyshevBoundedField`
     - `fields.ChebyshevField`
     - `~fields.BaseField.to_legacy` / `fields.field_from_legacy`
   * - `~lsst.afw.math.ProductBoundedField`
     - `fields.ProductField`
     - `~fields.BaseField.to_legacy` / `fields.field_from_legacy`
   * - `~lsst.afw.math.BackgroundMI` (interpolated)
     - `fields.SplineField`
     - `fields.field_from_legacy_background`
   * - `~lsst.afw.math.BackgroundMI` (approximated)
     - `fields.ChebyshevField`
     - `fields.field_from_legacy_background`
   * - `~lsst.afw.math.BackgroundList`
     - `fields.SumField`
     - `fields.field_from_legacy_background`
   * - `~lsst.afw.image.PhotoCalib`
     - `fields.BaseField`
     - `~fields.BaseField.to_legacy_photo_calib` / `fields.field_from_legacy_photo_calib`
   * - `~lsst.cell_coadds.StitchedApertureCorrection` (``lsst.cell_coadds``)
     - `cells.CellField <lsst.images.cells.CellField>`
     - `~lsst.images.cells.CellField.to_legacy_aperture_correction` / `~lsst.images.cells.CellField.from_legacy_aperture_correction`
   * - `~lsst.afw.math.Chebyshev1Function2D`
     - `fields.ChebyshevField`
     - `~fields.ChebyshevField.to_legacy_function2` / `~fields.ChebyshevField.from_legacy_function2`

Notes and Caveats
"""""""""""""""""

- `lsst.afw.math.BoundedField` (used directly for aperture corrections and indirectly by `lsst.afw.image.PhotoCalib`) corresponds directly to the `fields.BaseField` base class.

- The `lsst.afw.math.BackgroundMI` and `lsst.afw.math.BackgroundList` types are *also* mapped to the `fields.BaseField` hierarchy in `tadpl`, since those are also just calculated images.

- Field subclasses are closed to the ``fields.Field`` type-union (i.e. no external implementations are permitted; this greatly simplifies serialization).

- All `fields.BaseField` objects can be associated with units (via `astropy.units`).

- `cells.CellField <lsst.images.cells.CellField>` is a true `fields.BaseField`, but it is not directly serializable (instead, a ``dict`` with `~lsst.images.cells.CellField` values is serialized all at once) and is hence not a member of the ``fields.Field`` type-union.
  `~lsst.cell_coadds.StitchedApertureCorrection` is likewise not a true `~lsst.afw.math.BoundedField`; it only acts like one well enough to apply aperture corrections.

The `fields.field_from_legacy` and `fields.field_from_legacy_background` free functions can be used to convert from `lsst.afw` when the exact type is unknown.

PSF Models
^^^^^^^^^^

.. rst-class:: table-sm

.. list-table::
   :header-rows: 1
   :widths: 16 18 30

   * - ``lsst.afw`` PSF type
     - `tadpl` / `lsst.images` PSF type
     - Conversions
   * - `~lsst.afw.detection.Psf`
     - `psfs.PointSpreadFunction`
     - `~psfs.PointSpreadFunction.to_legacy` / `~psfs.PointSpreadFunction.from_legacy`
   * - `~lsst.meas.extensions.piff.PiffPsf` (``lsst.meas.extensions.piff``)
     - `psfs.PiffWrapper`
     - `~psfs.PiffWrapper.to_legacy` / `~psfs.PiffWrapper.from_legacy`
   * - `~lsst.meas.extensions.psfex.PsfExPsf` (``lsst.meas.extensions.psfex``)
     - `psfs.PSFExWrapper <lsst.images.psfs.PSFExWrapper>`
     - `~lsst.images.psfs.LegacyPointSpreadFunction.to_legacy` / `~lsst.images.psfs.LegacyPointSpreadFunction.from_legacy` (inherited)
   * - `~lsst.afw.detection.GaussianPsf`
     - `psfs.GaussianPointSpreadFunction`
     - `~psfs.GaussianPointSpreadFunction.to_legacy` / `~psfs.GaussianPointSpreadFunction.from_legacy`
   * - `~lsst.cell_coadds.StitchedPsf` (``lsst.cell_coadds``)
     - `cells.CellPointSpreadFunction <lsst.images.cells.CellPointSpreadFunction>`
     - `~lsst.images.cells.CellPointSpreadFunction.to_legacy` / `~lsst.images.cells.CellPointSpreadFunction.from_legacy`

Notes and Caveats
"""""""""""""""""

- There is no concept of "average position" in `~psfs.PointSpreadFunction`, so a position must always be used to evaluate the PSF model.

- The `~psfs.PointSpreadFunction` interface currently lacks a way to represent wavelength-dependent PSF models, as we do not want to rush the in-code definition of the independent spectral-dimension variable.

- `psfs.PSFExWrapper <lsst.images.psfs.PSFExWrapper>` just wraps the legacy `~lsst.meas.extensions.psfex.PsfExPsf`; it cannot be used when ``lsst.meas.extensions.psfex`` cannot be imported.

Camera Geometry
^^^^^^^^^^^^^^^

.. py:currentmodule:: lsst.images

.. rst-class:: table-sm

.. list-table::
   :header-rows: 1
   :widths: 16 18 30

   * - ``lsst.afw.cameraGeom`` type
     - `lsst.images` type
     - Conversions
   * - `~lsst.afw.cameraGeom.Detector`
     - `cameras.Detector`
     - `~cameras.Detector.to_legacy` / `~cameras.Detector.from_legacy`
   * - `~lsst.afw.cameraGeom.Amplifier`
     - `cameras.Amplifier`
     - `~cameras.Amplifier.to_legacy_builder` / `~cameras.Amplifier.from_legacy`
   * - `~lsst.afw.cameraGeom.DetectorType`
     - `cameras.DetectorType`
     - `~cameras.DetectorType.to_legacy` / `~cameras.DetectorType.from_legacy`
   * - `~lsst.afw.cameraGeom.ReadoutCorner`
     - `cameras.ReadoutCorner`
     - `~cameras.ReadoutCorner.to_legacy` / `~cameras.ReadoutCorner.from_legacy`
   * - `~lsst.afw.cameraGeom.Orientation`
     - `cameras.Orientation`
     - `~cameras.Orientation.to_legacy` / `~cameras.Orientation.from_legacy`
   * - `~lsst.afw.cameraGeom.TransformMap`
     - `cameras.CameraFrameSet`
     - `~cameras.CameraFrameSet.from_legacy` (from `lsst.afw.cameraGeom.Camera`)

Notes and Caveats
"""""""""""""""""

- There is no top-level `~lsst.afw.cameraGeom.Camera` equivalent yet, but we expect to add one eventually.

- `cameras.Detector` is mutable; no builder pattern needed.

- Assembly-stage bounding boxes are factored into optional sub-objects of `cameras.Amplifier`.

- Electronic parameters are superseded by calibration datasets for Rubin data.
