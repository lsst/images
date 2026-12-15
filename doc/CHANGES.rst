lsst-images 30.0.14 (2026-12-14)
================================

Miscellaneous Changes of Minor Interest
---------------------------------------

- Worked around a bug in the LSST DP2 ``visit_image`` rewrite script that
  incorrectly marked the "skyCorr" background as the subtracted one, with
  custom fix-on-read code for datasets in just the affected butler collections.
  (`DM-57473 <https://rubinobs.atlassian.net/browse/DM-57473>`_)

lsst-images 30.0.13 (2026-12-03)
================================

New Features
------------

- Added VisitImage.apply_background, which allows background models to be
  subtracted and restored even if they are in different units from the image
  itself. (`DM-56153 <https://rubinobs.atlassian.net/browse/DM-56153>`_)
- Added ``DifferenceImageTemplateInput`` and an ``inputs`` field to ``DifferenceImageTemplateInfo``, recording information about each image coadded into a template: its visit, detector, mid-exposure time, coadd weight, and the part of the science image its warp covers.
  The ``difference_image`` schema is now version 1.3.0; files written with earlier versions read with empty ``inputs``.
  Added ``Region.dilated_by``, which pads a region by a distance on all sides as ``Box.dilated_by`` does for a box, and ``Region.convex_hull``. (`DM-56879 <https://rubinobs.atlassian.net/browse/DM-56879>`_)
- Added a ``multithreaded`` option to ``read_archive``, ``open_archive`` and the ``read`` methods of the image classes.
  When it is set, the image, mask and variance of a ``MaskedImage``, ``VisitImage`` or ``CellCoadd`` in a FITS file can be read and decompressed in separate threads, as can the mask fractions, noise realizations and PSF of a ``CellCoadd``.
  Arrays compressed in tiles of at least 8000 pixels are each read in a thread of their own, in at most five threads.
  Arrays in tiles of at least 3000 pixels are read in two threads, and only when they are read whole; arrays in larger tiles read alongside them share those two threads.
  Everything else, where threads would be slower, is read in the calling thread after the threaded reads have finished, as is everything by default.
  Reads through the butler formatter are multithreaded. (`DM-57102 <https://rubinobs.atlassian.net/browse/DM-57102>`_)


Bug Fixes
---------

- Fixed an overzealous check in ``CellCoadd.to_legacy_cell_coadd`` that blocked valid conversions. (`DM-56622 <https://rubinobs.atlassian.net/browse/DM-56622>`_)
- Fixes compatibility with Piff 1.7 by stubbing out support for bandpasses in the serialization model (by requiring them to be `None`, for now). (`DM-56821 <https://rubinobs.atlassian.net/browse/DM-56821>`_)
- ``DifferenceImageTemplateInfo.from_legacy_psf`` now intersects each coadd with the detector bounding box in the detector frame, so the template ``bounds`` follow a distorted detector edge; previously a sliver along an edge where a patch boundary crossed it could fall outside every template's bounds. (`DM-56879 <https://rubinobs.atlassian.net/browse/DM-56879>`_)
- Fixed reading arrays from different HDUs of a FITS archive in different threads, which could return the wrong pixels or fail because every HDU is read through the same stream.
  Decompressing all of an array no longer waits for another thread to finish decompressing a different HDU; only the compressed bytes of each HDU are still read in turn. (`DM-57102 <https://rubinobs.atlassian.net/browse/DM-57102>`_)
- ``copy.deepcopy`` of any image type now runs its ``copy`` method.
  Previously a deepcopy of a ``VisitImage`` or similar would fail when reaching anything (such as a PSF) which does not support pickle. (`DM-57286 <https://rubinobs.atlassian.net/browse/DM-57286>`_)
- ``SkyProjectionAstropyView.pixel_bounds`` (and so the ``astropy_wcs`` of every image type) now reports bounds in the view's array-local pixel coordinates, starting at zero, like the rest of the view. Previously it reported them in the coordinates of the image's bounding box. (`DM-57327 <https://rubinobs.atlassian.net/browse/DM-57327>`_)


Performance Enhancement
-----------------------

- Sped up ``Mask.update``, and so reading masks stored as multiple integer planes, by copying bits in bulk instead of one plane at a time.
  Reading an LSSTCam visit image is about 2.4x faster. (`DM-57102 <https://rubinobs.atlassian.net/browse/DM-57102>`_)


Miscellaneous Changes of Minor Interest
---------------------------------------

- The minimum supported astropy version is now 7.2.1, since astropy 7.2.0 corrupts unsigned 64-bit integer images when writing them compressed. (`DM-57313 <https://rubinobs.atlassian.net/browse/DM-57313>`_)
- Updated and restructured the "For afw users" user guide page. (`DM-55873 <https://rubinobs.atlassian.net/browse/DM-55873>`_)

lsst-images v30.0.12 (2026-10-27)
=================================

New Features
------------

- Made the header cards of the file an image was read from available by name through ``GeneralizedImage.metadata``.
  Lookups check the image's own metadata first and then fall back to a case-insensitive lookup in ``MetadataView.external``, which is read-only and omits ``COMMENT`` and ``HISTORY`` cards.
  Use ``MetadataView.get_all`` to obtain every value of a repeated keyword. (`DM-54770 <https://rubinobs.atlassian.net/browse/DM-54770>`_)
- Improved the reports ``DifferenceImage``, ``VisitImage`` and ``BackgroundMap`` produce for ``describe``, ``rich`` and Jupyter.

  * ``DifferenceImage`` now describes its templates as a table and its convolution kernel as a child report; neither appeared before.
  * ``ConvolutionKernel`` is now describable, so it also has a readable ``repr`` and ``str``.
  * A full-frame ``VisitImage`` no longer repeats the sky corners its ``SkyProjection`` already tabulates more readably.
    A cutout keeps them, since its summary statistics still describe the whole image they were measured on.
  * ``BackgroundMap`` marks the background that was subtracted with a highlighted ``[SUBTRACTED]``, which a background merely *named* ``subtracted`` cannot be mistaken for.
  * Describing a ``VisitImage`` whose PSF could not be read now names it unreadable and describes the rest, instead of raising.
    A PSF model can need an optional package such as ``piff`` that the reader does not have installed. (`DM-55956 <https://rubinobs.atlassian.net/browse/DM-55956>`_)
- Added ``get_legacy_template_mask_planes`` for image differencing templates and ``get_legacy_optional_mask_planes`` for source injection planes.
  Conversions from legacy masks add an optional plane when the legacy mask has pixels set in it.
  ``Mask.to_legacy`` writes schema planes the plane map does not name under their own names.

  Added ``DifferenceImageTemplateInfo.from_legacy_psf``, which builds template provenance from a legacy template PSF and butler information held by the caller.

  Added ``psfs.GaussianPointSpreadFunction.to_legacy`` and ``psfs.GaussianPointSpreadFunction.from_legacy``, and ``VisitImage.to_legacy`` now also converts a Gaussian PSF.
  ``psfs.PointSpreadFunction.from_legacy`` converts an ``lsst.afw.detection.GaussianPsf`` to a ``psfs.GaussianPointSpreadFunction``.

  Made ``VisitImage.psf`` settable. (`DM-56116 <https://rubinobs.atlassian.net/browse/DM-56116>`_)
- Added an ``instrument`` field to ``DifferenceImageTemplateInfo``, set through a new ``instrument`` argument of ``DifferenceImageTemplateInfo.from_legacy`` and ``DifferenceImageTemplateInfo.from_legacy_psf``; it is ``"UNKNOWN"`` when the instrument could not be determined.
-  The ``difference_image`` schema is now version 1.2.0; files written with earlier versions read with ``instrument`` set to ``"UNKNOWN"``. (`DM-56663 <https://rubinobs.atlassian.net/browse/DM-56663>`_)
- ``VisitImage.from_legacy``, ``VisitImage.read_legacy``, and the ``DifferenceImage`` equivalents now use an ``ObservationInfo`` embedded in the legacy metadata as flat ``OBS_INFO`` FITS cards (as written by the ``lsst.obs.base`` raw formatter) instead of reconstructing one from the ``VisitInfo`` and the ``exposure`` dimension record.
  The embedded cards are stripped from the metadata attached to the converted image.
  ``obs_info_from_legacy`` gained a ``header`` parameter for this. (`DM-56697 <https://rubinobs.atlassian.net/browse/DM-56697>`_)

- Added ``CellCoadd.from_legacy_lazy`` which constructs a ``CellCoadd`` by converting a legacy ``lsst.afw.image.ExposureF`` by approximating the latters' lazy-evaluated coadd PSF and aperture corrections as piecewise constant on the cell grid.


API Changes
-----------

- ``GeneralizedImage.metadata`` now returns a ``MetadataView`` instead of a plain ``dict``.
  The view behaves as a mutable mapping over the image's own metadata, with read-only external metadata such as the primary FITS header layered underneath.
  Code that needs a plain ``dict`` should use ``metadata.copy()``.
  Adding a new key that case-insensitively matches an external key now raises `KeyError`.
  Assigning to ``GeneralizedImage.metadata`` now stores a copy of the assigned mapping instead of sharing it, so ``image.metadata = image.metadata`` disconnects an image's metadata from any subimages sharing it while keeping its contents, and ``image.metadata = {}`` disconnects it and starts empty. (`DM-54770 <https://rubinobs.atlassian.net/browse/DM-54770>`_)
- ``VisitImage.from_legacy``, ``VisitImage.read_legacy``,
  ``DifferenceImage.from_legacy`` and ``DifferenceImage.read_legacy`` now require an ``exposure_record`` keyword argument.

  In the equivalent butler conversions, ``exposure_record`` is a new _required_
  parameter.
  Note that if the header includes the ``ObservationInfo`` flat dict form (see above) that will be used directly and the exposure record will only be used for validation.

  In both cases, `None` can be passed explicitly to get a converted image
  without some ``ObservationInfo`` fields.

  Using butler metadata, or the new special ``ObservationInfo`` header serialization, instead of trying to re-translate a FITS header is a lot
  safer, because in almost all cases ``afw`` will have stripped and/or rewritten
  the FITS header with conventions the raw translators do not expect. (`DM-56143 <https://rubinobs.atlassian.net/browse/DM-56143>`_)
- Made ``AmplifierRawGeometry.prescan_bbox`` optional, so an amplifier with no prescan region (DECam, MegaPrime) keeps the rest of its raw geometry instead of failing to convert.
  The ``detector``, ``visit_image`` and ``difference_image`` schemas are now at version 1.1.0; files written at 1.0.0 can still be read, since the prescan box they carry is kept. (`DM-56146 <https://rubinobs.atlassian.net/browse/DM-56146>`_)


Bug Fixes
---------

- - ``Image.read_legacy``, ``Mask.read_legacy`` and ``MaskedImage.read_legacy`` now restore metadata saved in ``LSST IMAGES KEY`` / ``VALUE`` header cards, and no legacy reader keeps those cards as header metadata.
  - Reading uncompressed FITS images and FITS tables now returns arrays in native byte order, so an image read from an uncompressed file can be converted with ``to_legacy``. (`DM-54770 <https://rubinobs.atlassian.net/browse/DM-54770>`_)
- Skip legacy difference image templates with no actual overlap instead of failing to convert the entire difference image from legacy. (`DM-55829 <https://rubinobs.atlassian.net/browse/DM-55829>`_)
- Fixed some minor bugs relating to subsetting, partial background subtraction and missing validations. (`DM-55843 <https://rubinobs.atlassian.net/browse/DM-55843>`_)


lsst-images v30.0.11 (2026-08-13)
=================================

New Features
------------

- Finalized v1.0.0 of both the ``visit_image`` and ``difference_image`` schemas and all the schemas they depend on. (`DM-55798 <https://rubinobs.atlassian.net/browse/DM-55798>`_)
- Finalized the ``masked_image`` schema at 1.0.0.
  Previously it was implicitly frozen when ``cell_coadd`` schema was frozen. (`DM-55799 <https://rubinobs.atlassian.net/browse/DM-55799>`_)
- Reworked the schema test fixtures into a per-version tree at ``tests/data/schemas`` that mirrors the frozen schema documents, and made every fixture read through its live model on every test run.

  Added admin command line tooling to manage schemas. (`DM-55540 <https://rubinobs.atlassian.net/browse/DM-55540>`_)
- * Added rich pretty-printing of the image data models and components to allow detailed descriptions to be provided in Jupyter notebooks.
  * Added a new ``describe()`` method that can be used to get a report summarizing the object.
  * Added a new ``lsst-images-admin describe`` command-line subcommand to give a detailed report of any file. (`DM-55612 <https://rubinobs.atlassian.net/browse/DM-55612>`_ and `DM-55659 <https://rubinobs.atlassian.net/browse/DM-55659>`_)


API Changes
-----------

- Added fixture-management helpers to ``lsst.images.tests`` and added ``lsst.images.serialization.migration``, the decorator that registers a per-schema migration from one data-model major to the next. (`DM-55540 <https://rubinobs.atlassian.net/browse/DM-55540>`_)

Bug Fixes
---------

- Fixed bug in ``CellCoadd.apply_background`` when a subset of the image had been extracted but the background was using the full box. (`DM-55652 <https://rubinobs.atlassian.net/browse/DM-55652>`_)


Miscellaneous Changes of Minor Interest
---------------------------------------

- Cell-coadd aperture corrections can how have different missing cells (and hence different bounds) for different fields.

  This does not change serialization schemas at all, but it will change how serialized cell aperture correction fields with NaNs are interpreted (previously some NaNs would not have been reflected in the bounds). (`DM-55521 <https://rubinobs.atlassian.net/browse/DM-55521>`_)
- Added ``lsst.images.serialization.schema_dependencies``, which reports every schema whose content is inlined into another schema's frozen document, following base classes as well as fields, transitively.
  ``write_frozen_schemas`` now refuses to freeze a schema that depends on a schema still in development(`DM-55799 <https://rubinobs.atlassian.net/browse/DM-55799>`_)

lsst-images v30.0.10 (2026-07-22)
=================================

New Features
------------

- Schema URLs such as ``https://images.lsst.io/schemas/image-1.0.0`` now resolve to generated documentation pages with field tables and composition diagrams, with the raw JSON Schema published alongside.
  The JSON schemas are frozen into the ``schemas/`` directory of the repository, kept current with ``lsst-images-admin schemas write`` and guarded by a regression test.
  External packages providing schemas can override ``ArchiveTree.SCHEMA_URL_BASE`` to mint schema URLs under their own documentation site, freeze them with ``lsst-images-admin schemas write --package``, and generate matching pages with ``lsst.images.schema_docs.generate_schema_docs``; schema URL parsing on read now validates the URL shape instead of requiring the ``images.lsst.io`` host. (`DM-55473 <https://rubinobs.atlassian.net/browse/DM-55473>`_)
- Modified the Butler formatter to accept a legacy `lsst.geom.Box2I` as the ``bbox`` parameter.

  This is necessary to allow code using storage class conversion to get a legacy type to work even when using parameters. (`DM-55584 <https://rubinobs.atlassian.net/browse/DM-55584>`_)


API Changes
-----------

- ``XY`` and ``YX`` pairs are now serialized as JSON objects with ``x`` and ``y`` keys instead of two-element arrays, so the dimension order is explicit in serialized files.
  Validation (and therefore reading) still accepts the previous array form, which remains in files that cannot be rewritten and so stays readable indefinitely, even if a future schema version stops documenting it.
  Pydantic model fields that parameterize a pair (e.g. ``YX[int]``) must use the new ``lsst.images.SerializableXY`` / ``lsst.images.SerializableYX`` annotations to get this serialization, because Pydantic bypasses custom schema hooks for parameterized named tuples. (`DM-55473 <https://rubinobs.atlassian.net/browse/DM-55473>`_)
- Added ``GeneralizedImage.bbox_from_sky_circle`` and ``Box.from_sky_circle`` to calculate a bounding box from an RA/Dec and radius. (`DM-55514 <https://rubinobs.atlassian.net/browse/DM-55514>`_)
- Renamed ``lsst.images.cells.CellCoadd.from_legacy`` to ``from_legacy_cell_coadd``, for consistency with the to-legacy conversion methods. (`DM-55584 <https://rubinobs.atlassian.net/browse/DM-55584>`_)

Documentation Changes
---------------------

- Generated content for the new documentation site at https://images.lsst.io (`SP-3230 <https://rubinobs.atlassian.net/browse/SP-3230>`_)

Bug Fixes
---------

- Fixed retrieval of datasets using a storage class override in remote butler. (`DM-55581 <https://rubinobs.atlassian.net/browse/DM-55581>`_)


Miscellaneous Changes of Minor Interest
---------------------------------------

- Added schema versioning to ``ObservationSummaryStats``. (`DM-55538 <https://rubinobs.atlassian.net/browse/DM-55538>`_)


lsst-images v30.0.9 (2026-07-15)
================================

New Features
------------

- Added the TEx PSF residual-ellipticity correlation metrics (``psfTE1e1`` through ``psfTE4ex``, covering TE1-TE4 and their e1/e2/ex components) to ``ObservationSummaryStats``, synchronized from ``lsst.afw.image.ExposureSummaryStats``. (`DM-46582 <https://rubinobs.atlassian.net/browse/DM-46582>`_)
- * Butler metadata-component reads now cache the serialization tree of the most recently read dataset, so requesting several metadata components of one dataset (for example ``sky_projection`` then ``obs_info``) opens the file only once.
    Components that need pixel, table, or archive-pointer data still fall back to reading the file, decided at runtime by probing the tree with the new ``lsst.images.serialization.DetachedArchive``.
  * The butler formatter now understands a special ``"components"`` component that returns several components from a single ``get`` as a `dict` keyed by component name.
    Pass a ``components`` parameter listing the components to read; if it is omitted, all components are returned.
  * Added a ``lsst-images-admin fuzz-masked-image`` subcommand that shuffles the image, mask, and variance pixels of a ``MaskedImage`` within tiles so a file can be released as public test data.
    It reads any supported format, writes the format chosen by the output extension, and applies lossy RICE compression to the science planes for FITS output.
  * Added ``lsst.images.Mask.add_planes`` (and the single-plane convenience ``add_plane``) to derive a new ``lsst.images.Mask`` with mask planes added and/or dropped; it always reallocates the backing array, so views of the original mask are unaffected.
    ``lsst.images.MaskedImage.mask`` is now settable, so a grown mask can be assigned back to a masked image.
  * Added ``lsst.images.Image.from_hdu_list`` and ``lsst.images.MaskedImage.from_hdu_list`` to reconstruct an ``Image`` or ``MaskedImage`` from the cut-down FITS HDU lists written by ``dax_images_cutout`` (an ``lsst.images`` file with its JSON-tree and index HDUs dropped), so they can be re-serialized as normal ``lsst.images`` files.
    Reconstruction from a legacy (``afw``-written) mask keeps the ``MP_*`` mask-plane cards (re-indexed to the reshuffled schema) for legacy tooling; the normal ``lsst.images`` reader strips them on read since the serialized schema is authoritative. (`DM-55210 <https://rubinobs.atlassian.net/browse/DM-55210>`_)
- Added difference kernel (``kernel``) and provenance (``templates``) components to ``DifferenceImage``. (`DM-55220 <https://rubinobs.atlassian.net/browse/DM-55220>`_)
- Added a ``lsst-images-admin diagram`` subcommand that renders the composition layout of a serialization model (e.g. ``visit-image`` or ``cell-coadd``) as Mermaid, Graphviz ``dot``, or an ASCII ``tree``.
  By default it labels nodes with the public class names (``Image``, ``SkyProjection``, ...) and shows only model composition; pass ``--attributes`` to include scalar fields, ``--serialization-names`` to use the raw model names, ``--collapse``/``--expand``/``--expand-leaves`` to tune which helper models are drawn, and ``--hide-field``/``--hide-type`` to clip fields or whole types.
  With ``--from-file`` it diagrams the concrete structure of a serialized file (reading only the reference tree, not pixels), collapsing unions such as the PSF to the type actually stored. (`DM-55281 <https://rubinobs.atlassian.net/browse/DM-55281>`_)
- The generic ``read_archive`` and ``open_archive`` APIs now accept a seekable binary stream in addition to a path, so in-memory data (e.g., a VO cutout service response) can be read without writing it to disk first: ``read_archive(io.BytesIO(data))``.
  The format is identified from the stream's leading bytes, with an optional ``format`` argument to override; compressed streams are rejected with an error telling the caller to decompress first.
  Paths with a ``.gz`` or ``.zst`` compression suffix are decompressed transparently through a temporary file for all supported formats.
  Reading zstd-compressed files requires Python 3.14 or the ``zstandard`` package. (`DM-55385 <https://rubinobs.atlassian.net/browse/DM-55385>`_)
- * Added support for broadcasting, array-like inputs, and ``XY`` / ``YX`` arguments to ufunc-like methods, including ``Bounds.contains``, ``Transform.apply*``, and ``BaseField.__call__``.
  * Added a ``MaskSchema.interpret`` method for identifying which mask planes are set on a given pixel. (`DM-55422 <https://rubinobs.atlassian.net/browse/DM-55422>`_)


API Changes
-----------

- The generic serialization entry points have been renamed: ``lsst.images.serialization.read`` is now ``read_archive``, ``write`` is now ``write_archive``, and ``open`` is now ``open_archive``.
  The old names have been removed outright; no deprecation aliases are provided. (`DM-55421 <https://rubinobs.atlassian.net/browse/DM-55421>`_)
- * Changed ``CellCoadd.to_legacy`` API to return an ``lsst.afw.image.ExposureF`` to make it consistent with the other imaging classes.
    This allows for a consistent experience for the users where they do not have to check whether they have a ``VisitImage`` or ``CellCoadd`` to work out what the return type is going to be.
    The corollary of this change is that there is now ``CellCoadd.to_legacy_cell_coadd``.
    ``CellCoadd.to_legacy_exposure`` has been removed with no deprecation period.

  * The ``lsst.images.Box`` constructor now raises `TypeError` if its arguments are not `Interval <tadpl.Interval>` instances, instead of silently constructing a broken box. (`DM-55488 <https://rubinobs.atlassian.net/browse/DM-55488>`_)

Documentation Changes
---------------------

- Added a transition documentation page for users familiar with ``lsst.afw`` types. (`DM-54936 <https://rubinobs.atlassian.net/browse/DM-54936>`_)

Bug Fixes
---------

- * Unified the logic for determination of multiple versions of a single extension, fixing overwrites in the NDF writer.
  * Added a name shrinker for NDF output to ensure that files written out can be read by the Starlink software tools (which limits structure and component names to 15 characters). (`DM-55183 <https://rubinobs.atlassian.net/browse/DM-55183>`_)
- * Fixed read of bounding box cutouts for ``VisitImage`` and ``DifferenceImage``.

  * Each HDU written to a ``lsst.images`` FITS file now includes a ``DATE`` header card recording the UTC time the header was created, as required by the FITS standard. (`DM-55210 <https://rubinobs.atlassian.net/browse/DM-55210>`_)
- * Fixed reading of ``.fits.gz`` files, which were dispatched to the FITS backend but handed to it still compressed.
  * Fixed reading of ``cell_aperture_correction_map`` archives in a process that has not otherwise imported ``lsst.images.cells``: the schema was missing from the built-in provider table and the ``lsst.images.schemas`` entry points, so the schema-driven lazy import could not find it. (`DM-55385 <https://rubinobs.atlassian.net/browse/DM-55385>`_)
- * Fixed ``lsst.images.SkyProjection.to_legacy`` failing with ``No frame with domain PIXELS found`` for projections created by ``from_fits_wcs``, including projections read back from serialized files such as image cutouts.
    ``lsst.afw.geom.SkyWcs`` requires the pixel frame's AST domain to be ``PIXELS``, while this package follows the AST/NDF convention of ``PIXEL``; the domain is now renamed in the converted copy. (`DM-55488 <https://rubinobs.atlassian.net/browse/DM-55488>`_)


Miscellaneous Changes of Minor Interest
---------------------------------------

- Improved the performance of the FITS reader when accessing remote objects by ensuring that we only open the file once (previously it was opened once to find the relevant schema and then again to do the full read) across all backends and for FITS specifically we have increased the block size used by ``fsspec``. (`DM-55217 <https://rubinobs.atlassian.net/browse/DM-55217>`_)
- Made generalized image ``__getitem__(...)`` calls return a view, not ``self``. (`DM-55422 <https://rubinobs.atlassian.net/browse/DM-55422>`_)


lsst-images v30.0.8 (2026-06-09)
================================

New Features
------------

- Added the ``CellCoadd`` class and format, as well as associated PSF and provenance types. (`DM-54225 <https://rubinobs.atlassian.net/browse/DM-54225>`_)
- Added psf star shapelet decomposition parameters and metrics to the ``ObservationSummaryStats`` class. (`DM-54482 <https://rubinobs.atlassian.net/browse/DM-54482>`_)
- Added a ``GeneralFrame`` type so we can represent transforms and projections where there are no identifiers (or none worth standardizing) for the pixel coordinate system. (`DM-54555 <https://rubinobs.atlassian.net/browse/DM-54555>`_)
- Added ``VisitImage.to_legacy`` for conversion from ``VisitImage`` to ``lsst.afw.image.Exposure``. (`DM-54556 <https://rubinobs.atlassian.net/browse/DM-54556>`_)
- Added schema versioning (``schema_version``, ``min_read_version``, computed ``schema_url``) to every top-level Pydantic serialization model, and integer-major container-format stamps (``FMTVER`` for FITS, ``FORMAT_VERSION`` for NDF, plus ``DATAMODL`` / ``DATA_MODEL`` schema-URL keywords).
  Files written before this change continue to read; absent stamps are interpreted as the v1 defaults. (`DM-54557 <https://rubinobs.atlassian.net/browse/DM-54557>`_)
- Added the ``Detector`` and ``Amplifiers`` classes, as well as a ``detector`` component for ``VisitImage``. (`DM-54558 <https://rubinobs.atlassian.net/browse/DM-54558>`_)
- Reworked the ``Polygon`` class into a two-type hierarchy (``Region`` is the new base class) that implements the ``Bounds`` protocol, and added a ``bounds`` attribute to ``VisitImage``. (`DM-54559 <https://rubinobs.atlassian.net/browse/DM-54559>`_)
- Added the ``fields`` subpackage, with 2-d Chebyshev, spline, product, and sum maps.

  These are intended as successors to the ``lsst.afw.math.BoundedField`` and
  ``lsst.afw.math.BackgroundList`` types. (`DM-54571 <https://rubinobs.atlassian.net/browse/DM-54571>`_)
- Added aperture corrections to ``VisitImage``. (`DM-54572 <https://rubinobs.atlassian.net/browse/DM-54572>`_)
- Added ``ObservationSummaryStats`` as a class analogous to the legacy ``afw`` ``ExposureSummaryStats`` class.
  This class is attached to the ``VisitImage.summary_stats`` property. (`DM-54575 <https://rubinobs.atlassian.net/browse/DM-54575>`_)
- Added higher-order moment-based metrics (``coma1[2]``, ``trefoil1[2]``, ``kurtosis``, ``e4_1``, and ``e4_2``) to the ``ObservationSummaryStats`` class. (`DM-54675 <https://rubinobs.atlassian.net/browse/DM-54675>`_)
- Added a ``json`` subpackage with support for pure JSON I/O (for small objects). (`DM-54780 <https://rubinobs.atlassian.net/browse/DM-54780>`_)
- * Added an experimental HDF5 file writer.
    The initial version supports Masked Image and Visit Image and uses the `Starlink NDF data model <https://ui.adsabs.harvard.edu/abs/2015A%26C....12..146J%2F/abstract>`_ layered on `top of HDF5 <https://ui.adsabs.harvard.edu/abs/2015A%26C....12..221J/abstract>`_.
    The files created by this writer are compatible with all the Starlink software with the caveat that the Starlink software does not understand more than 8 mask bits and the Starlink software does not understand the ``.MORE.LSST`` extensions.
    The Starlink software will understand FITS headers and our full WCS.
  * Unified the Butler formatters such that they now write the file format configured by the Butler datastore (defaulting to FITS) and will determine how to read the file based on the file extension. (`DM-54817 <https://rubinobs.atlassian.net/browse/DM-54817>`_)
- Added column for reference catalog source density (in number per degrees**2) to the ``ObservationSummaryStats`` class. (`DM-54866 <https://rubinobs.atlassian.net/browse/DM-54866>`_)
- Added a mapping of background models to ``VisitImage`` and ``CellCoadd``. (`DM-54910 <https://rubinobs.atlassian.net/browse/DM-54910>`_)
- Added a ``photometric_scaling`` component to ``VisitImage``. (`DM-54912 <https://rubinobs.atlassian.net/browse/DM-54912>`_)
- * Added the ``DifferenceImage`` class.
  * Added ``VisitImage.to_legacy`` and associated helpers and fixes.

    Includes a small modifications to the PIFF PSF serialization schema. (`DM-55036 <https://rubinobs.atlassian.net/browse/DM-55036>`_)
- * Added aperture corrections and legacy conversions to ``CellCoadd``.
  * Added support for FITS compression recipes in the butler formatter. (`DM-55129 <https://rubinobs.atlassian.net/browse/DM-55129>`_)
- * Added the ``lsst-images-admin`` command-line tool (also runnable as ``python -m lsst.images``) with ``convert`` (legacy FITS to a new format, for visit images, difference images, and cell coadds, with a ``--preserve-quantization`` option that is on by default), ``inspect`` (schema URL, container format version, and registered Python class), ``reformat`` (rewrite a file in a different container format, such as FITS to NDF), ``minify``, ``extract-test-data``, and ``verify-rewrite`` subcommands.
  * Added ``lsst.images.serialization.backend_for_path`` and ``InputArchive.get_basic_info`` as public APIs for resolving a backend by file suffix and reading basic archive information.
  * Added ``lsst.images.serialization.read`` and ``lsst.images.serialization.write``, which dispatch by file suffix; ``read`` infers the in-memory type from the file's schema and returns the deserialized object directly.
    Also added ``class_for_schema`` and ``public_type_for_schema`` for looking up the registered ``ArchiveTree`` subclass and the in-memory Python type for a ``schema_name``.
    ``open`` and ``read`` accept an optional ``cls`` argument that validates the deserialized type and narrows the static return type.
  * Added ``lsst.images.serialization.open``, a context-manager reader for efficiently pulling an individual component (``reader.get_component("projection")``), the whole object (``reader.read()``), or the metadata and butler info stored alongside it, layered on the new ``InputArchive.open_tree`` primitive.
  * Added ``GeneralizedImage.read`` (a classmethod) and ``GeneralizedImage.write``, inherited by ``Image``, ``Mask``, ``MaskedImage``, ``ColorImage``, ``VisitImage``, and ``DifferenceImage``, as discoverable thin wrappers over the generic ``read`` / ``write`` functions. (`DM-55131 <https://rubinobs.atlassian.net/browse/DM-55131>`_)


API Changes
-----------

- * Removed the ``obs_info`` component from ``Image``, ``Mask``, and ``MaskedImage``, in favor of defining it directly on ``VisitImage``.
  * Fully unified the butler formatters into ``lsst.images.formatters.GenericFormatter`` and deleted the old ones. (`DM-54976 <https://rubinobs.atlassian.net/browse/DM-54976>`_)


Bug Fixes
---------

- Bug fixes uncovered while strengthening round-trip tests:

  * ``CellPointSpreadFunctionSerializationModel.array`` now accepts ``InlineArrayModel`` alongside ``ArrayReferenceModel``, so a ``CellCoadd`` whose PSF kernel gets inlined (e.g. via the JSON archive) round-trips through Pydantic again.
  * The starlink-pyast ``Object`` wrapper now has a content-based ``__eq__`` (mirroring the structural equality already provided by ``astshim.Object``), so two ``FrameSet``\ s with identical content but different wrapper instances compare equal.
  * ``assert_psfs_equal`` no longer self-intersects ``psf1.bounds.bbox`` when picking default evaluation points, and compares ``bounds.contains`` symmetrically rather than relying on ``compute_kernel_image`` to raise — robust for ``CellPointSpreadFunction``, whose evaluation does not always raise on out-of-domain points. (`DM-55089 <https://rubinobs.atlassian.net/browse/DM-55089>`_)


Miscellaneous Changes of Minor Interest
---------------------------------------

- Added structural equality and round-trip test helpers:

  * ``AmplifierCalibrations``, ``Detector``, ``CameraFrameSet``, and the ``BaseField``
    subclasses (``ChebyshevField``, ``ProductField``, ``SplineField``, ``SumField``) now define a content-based ``__eq__``, so two instances that round-trip identically compare equal.
  * New ``assert_visit_images_equal`` and ``assert_cell_coadds_equal`` helpers in ``lsst.images.tests`` cover every type-specific attribute (PSF, detector, filter, summary stats, backgrounds, polygon bounds, cell grid, missing cells, patch/tract, band, ...) so a single call now drives a full round-trip fidelity check.
  * ``TemporaryButler`` accepts a ``format=`` keyword that overlays a per-storage-class formatter binding so ``GenericFormatter`` writes the requested backend instead of falling back to its ``.fits`` default — used by the round-trip helpers to ensure butler-path artifacts match the extension the test asserts against. (`DM-55089 <https://rubinobs.atlassian.net/browse/DM-55089>`_)
- Reworked how ``ObservationInfo`` is shared and serialized in ``MaskedImage`` and its subclasses. (`DM-54555 <https://rubinobs.atlassian.net/browse/DM-54555>`_)
- Switched from 1-based to 0-based bit indexing in Mask FITS headers. (`DM-54617 <https://rubinobs.atlassian.net/browse/DM-54617>`_)
- Fixed models to support JSON Schema creation and validation. (`DM-54987 <https://rubinobs.atlassian.net/browse/DM-54987>`_)


An API Removal or Deprecation
-----------------------------

- * Removed the per-backend ``read`` and ``read_tree`` functions (``lsst.images.fits.read``, ``lsst.images.json.read``, ``lsst.images.ndf.read``) and the ``read_fits`` / ``write_fits`` methods on ``Image``, ``Mask``, and ``MaskedImage``, along with the ``ReadResult`` return type.
    Use the ``read`` / ``write`` methods on the image classes (or the generic ``lsst.images.serialization.read`` / ``write`` with the optional ``cls`` argument) for whole-object access, and ``lsst.images.serialization.open`` for components, metadata, and butler info.
    Schema-less Starlink NDFs are now read with ``lsst.images.ndf.read_starlink``. (`DM-55131 <https://rubinobs.atlassian.net/browse/DM-55131>`_)


lsst-images v30.0.6 (2026-04-07)
================================

New Features
------------

- Implemented ``to_legacy`` conversion for ``Transform`` and ``Projection``. (`DM-54551 <https://rubinobs.atlassian.net/browse/DM-54551>`_)
- Added the ``ColorImage`` class and format for RGB images. (`DM-54220 <https://rubinobs.atlassian.net/browse/DM-54220>`_)
- Added a flexible metadata dictionary and optional butler provenance to all top-level serialization models and generalized images. (`DM-54285 <https://rubinobs.atlassian.net/browse/DM-54285>`_)
- Added more slicing support to all generalized images, with ``.local`` and ``.absolute`` proxy properties to make the indexing conventions clearer. (`DM-54292 <https://rubinobs.atlassian.net/browse/DM-54292>`_)
- Added ``GaussianPointSpreadFunction`` PSF class. (`DM-54472 <https://rubinobs.atlassian.net/browse/DM-54472>`_)


Miscellaneous Changes of Minor Interest
---------------------------------------

- Improved the test coverage of the image classes.
  This uncovered some minor bugs that have also been fixed. (`DM-54472 <https://rubinobs.atlassian.net/browse/DM-54472>`_)

lsst-images v30.0.4 (2026-03-02)
================================

First public release of package.

New Features
------------

- Added FITS tile compression support and import-read support for ``lsst.afw.image.MaskedImage``. (`DM-53698 <https://rubinobs.atlassian.net/browse/DM-53698>`_)
- Added support for ``ObservationInfo`` to be attached to images.
  ``VisitImage`` will construct this object from legacy images. (`DM-54279 <https://rubinobs.atlassian.net/browse/DM-54279>`_)
