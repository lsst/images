Admin CLI
=========

``lsst.images`` adds the commands on this page to the ``tadpl-admin`` command, which is available once both packages are installed.
The commands that ``tadpl`` itself provides, such as ``inspect``, ``describe`` and ``diagram``, are documented on the :external+tadpl:doc:`tadpl admin CLI page <admin-cli>`.

We are explicitly noting them as administrative commands to allow you to see how the system works but are not promising that the interfaces for these commands will not change or the output.
With that in mind, using these commands in operational scripts should be considered a risk.
Please contact us if there is functionality you rely on that you would like to have a stronger backwards compatibility contract.

.. contents:: Subcommands
    :local:
    :depth: 3

.. click:: lsst.images.cli._convert:convert
    :prog: tadpl-admin convert
    :nested: full

.. click:: lsst.images.tests.extract_legacy_test_data:extract_test_data
    :prog: tadpl-admin extract-test-data
    :nested: full

.. click:: lsst.images.tests.extract_obs_info_test_data:extract_obs_info_test_data
    :prog: tadpl-admin extract-obs-info-test-data
    :nested: full

.. click:: lsst.images.tests.verify_rewrite:verify_rewrite
    :prog: tadpl-admin verify-rewrite
    :nested: full
