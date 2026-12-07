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

"""Tests for how the conversions to and from afw types are added to the
tadpl classes.
"""

from __future__ import annotations

import inspect
import pickle
import subprocess
import sys
import types
import typing

import numpy as np
import pytest
from tadpl import Box, Image, Interval, MaskedImage, MaskPlane
from tadpl.psfs import PointSpreadFunction
from tadpl.tests import RoundtripFits

from lsst.images._legacy_methods._attach import _ATTACHED, attach
from lsst.images._legacy_methods._geom import box_from_legacy, box_to_legacy, coerce_legacy_bbox
from lsst.images._legacy_methods._image import image_from_legacy
from lsst.images._legacy_methods._mask import mask_plane_read_legacy
from lsst.images._legacy_methods._masked_image import masked_image_from_legacy_hdu_list
from lsst.images._legacy_methods.psfs._base import psf_from_legacy

try:
    import lsst.geom

    HAVE_LEGACY = True
except ImportError:
    HAVE_LEGACY = False

skip_no_legacy = pytest.mark.skipif(not HAVE_LEGACY, reason="lsst legacy packages could not be imported.")


def _one(self: object) -> int:
    return 1


def _two(self: object) -> int:
    return 2


def test_attach_adds_each_kind_of_method() -> None:
    """A plain function becomes a method, and a wrapped one keeps its kind."""

    class Target:
        pass

    def make() -> str:
        return "made"

    def name_of(cls: type) -> str:
        return cls.__name__

    attach(Target, one=_one, make=staticmethod(make), name_of=classmethod(name_of))
    assert Target().one() == 1  # type: ignore[attr-defined]
    assert Target.make() == "made"  # type: ignore[attr-defined]
    assert Target.name_of() == "Target"  # type: ignore[attr-defined]


def test_attach_refuses_to_replace_an_attribute_of_the_class() -> None:
    """A name the class defines for itself is left alone."""

    class Target:
        def one(self) -> int:
            return 0

    with pytest.raises(TypeError, match="already has an attribute 'one'"):
        attach(Target, one=_one)
    assert Target().one() == 0


def test_attach_refuses_to_hide_an_inherited_attribute() -> None:
    """A name a base class defines for itself is left alone too."""

    class Base:
        def one(self) -> int:
            return 0

    class Derived(Base):
        pass

    with pytest.raises(TypeError, match="Base already has an attribute 'one'"):
        attach(Derived, one=_one)
    assert Derived().one() == 0


def test_attach_lets_a_subclass_have_its_own_conversion() -> None:
    """A method attached to a base class can be attached to a subclass, but
    not to the same class twice.
    """

    class Base:
        pass

    class Derived(Base):
        pass

    attach(Base, number=_one)
    attach(Derived, number=_two)
    assert Base().number() == 1  # type: ignore[attr-defined]
    assert Derived().number() == 2  # type: ignore[attr-defined]
    with pytest.raises(TypeError, match="already has an attribute 'number'"):
        attach(Base, number=_two)


def test_attached_methods_keep_their_kind() -> None:
    """A plain function is an instance method and a wrapped one keeps its
    kind.
    """
    assert inspect.isfunction(inspect.getattr_static(Box, "to_legacy"))
    assert isinstance(inspect.getattr_static(Box, "from_legacy"), classmethod)
    assert isinstance(inspect.getattr_static(MaskPlane, "read_legacy"), classmethod)
    assert isinstance(inspect.getattr_static(Image, "from_legacy"), staticmethod)
    assert isinstance(inspect.getattr_static(MaskedImage, "from_legacy_hdu_list"), classmethod)


def test_attached_methods_describe_their_own_arguments() -> None:
    """A method's signature is that of its function, less the object or
    class it is bound to.
    """
    assert inspect.signature(Box.to_legacy) == inspect.signature(box_to_legacy)  # type: ignore[attr-defined]
    assert inspect.signature(Image.from_legacy) == inspect.signature(image_from_legacy)  # type: ignore[attr-defined]
    # A class method whose function has no class argument.
    assert inspect.signature(MaskPlane.read_legacy) == inspect.signature(  # type: ignore[attr-defined]
        mask_plane_read_legacy
    )
    # Class methods whose functions do take the class.
    assert inspect.signature(Box.from_legacy) == inspect.signature(box_from_legacy)  # type: ignore[attr-defined]
    function_parameters = list(inspect.signature(masked_image_from_legacy_hdu_list).parameters.values())
    method_parameters = list(
        inspect.signature(MaskedImage.from_legacy_hdu_list).parameters.values()  # type: ignore[attr-defined]
    )
    assert method_parameters == function_parameters[1:]


def _tadpl_methods() -> list[tuple[type, str]]:
    """Return the (class, name) pairs attached to tadpl classes, leaving out
    the classes that the tests here define.
    """
    return sorted(
        (pair for pair in _ATTACHED if pair[0].__module__.startswith("tadpl")),
        key=lambda pair: (pair[0].__qualname__, pair[1]),
    )


def test_attached_methods_are_named_for_their_attribute() -> None:
    """A method has the name of the attribute it is found under, while the
    function it is made from keeps its own.
    """
    methods = _tadpl_methods()
    assert methods
    for cls, name in methods:
        attribute = inspect.getattr_static(cls, name)
        function = getattr(attribute, "__func__", attribute)
        assert function.__name__ == name
        assert function.__qualname__ == f"{cls.__qualname__}.{name}"
    assert box_to_legacy.__name__ == "box_to_legacy"
    assert box_to_legacy.__qualname__ == "box_to_legacy"
    assert image_from_legacy.__name__ == "image_from_legacy"


def test_attached_methods_pickle() -> None:
    """A method can be pickled as it is found on its class or on an
    instance, and so can the function it is made from.
    """
    for cls, name in _tadpl_methods():
        method = getattr(cls, name)
        assert pickle.loads(pickle.dumps(method)) == method, f"{cls.__qualname__}.{name}"
    box = Box.factory[3:6, -2:1]
    bound = pickle.loads(pickle.dumps(box.to_legacy))  # type: ignore[attr-defined]
    assert bound.__self__ == box
    assert bound.__func__ is Box.to_legacy  # type: ignore[attr-defined]
    assert pickle.loads(pickle.dumps(box_to_legacy)) is box_to_legacy
    assert pickle.loads(pickle.dumps(image_from_legacy)) is image_from_legacy


def test_from_legacy_makes_an_instance_of_its_class() -> None:
    """`~tadpl.Box.from_legacy` and `~tadpl.Interval.from_legacy` called
    on a subclass return an instance of that subclass.
    """

    class SubInterval(Interval):
        pass

    class SubBox(Box):
        pass

    legacy_interval = types.SimpleNamespace(begin=3, end=6)
    legacy_box = types.SimpleNamespace(y=legacy_interval, x=types.SimpleNamespace(begin=-2, end=1))
    interval = SubInterval.from_legacy(legacy_interval)  # type: ignore[attr-defined]
    assert type(interval) is SubInterval
    assert (interval.start, interval.stop) == (3, 6)
    box = SubBox.from_legacy(legacy_box)  # type: ignore[attr-defined]
    assert type(box) is SubBox
    assert box == Box.factory[3:6, -2:1]
    assert type(Box.from_legacy(legacy_box)) is Box  # type: ignore[attr-defined]
    assert type(box_from_legacy(legacy_box)) is Box


def test_attached_methods_look_names_up_in_their_own_module() -> None:
    """A method resolves names, such as those in its annotations, in the
    module that it says it comes from.
    """
    for cls, name in sorted(_ATTACHED, key=lambda pair: (pair[0].__qualname__, pair[1])):
        attribute = inspect.getattr_static(cls, name)
        function = getattr(attribute, "__func__", attribute)
        assert function.__globals__ is vars(sys.modules[function.__module__]), f"{cls.__qualname__}.{name}"
    # A class method whose function has no class argument.
    hints = typing.get_type_hints(PointSpreadFunction.from_legacy)  # type: ignore[attr-defined]
    assert hints == typing.get_type_hints(psf_from_legacy)


def test_importing_a_conversion_module_attaches_the_methods() -> None:
    """Importing any module of this package, as the butler does to find a
    converter, is enough to add the methods to the tadpl classes.
    """
    code = (
        "import tadpl\n"
        "assert not hasattr(tadpl.Box, 'to_legacy')\n"
        "import lsst.images._legacy_methods._geom\n"
        "assert hasattr(tadpl.Box, 'to_legacy')\n"
        "assert hasattr(tadpl.Image, 'from_legacy')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_package_can_be_imported_again() -> None:
    """The package imports again after it has been dropped from
    `sys.modules`, as patching `sys.modules` around its first import does,
    and the tadpl classes then carry the methods of the new import.
    """
    code = (
        "import importlib\n"
        "import sys\n"
        "import tadpl\n"
        "import lsst.images\n"
        "first = tadpl.Box.to_legacy\n"
        "for name in [n for n in sys.modules if n == 'lsst.images' or n.startswith('lsst.images.')]:\n"
        "    del sys.modules[name]\n"
        "import lsst.images\n"
        "assert tadpl.Box.to_legacy is not first\n"
        "geom = sys.modules['lsst.images._legacy_methods._geom']\n"
        "assert tadpl.Box.to_legacy.__globals__ is vars(geom)\n"
        "importlib.reload(sys.modules['lsst.images._legacy_methods._attach'])\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@skip_no_legacy
def test_class_method_conversions_work_from_class_and_instance() -> None:
    """A class method conversion gives the same answer called on the class
    or on an instance.
    """
    box = Box.factory[3:6, -2:1]
    legacy = lsst.geom.Box2I(lsst.geom.Point2I(-2, 3), lsst.geom.Extent2I(3, 3))
    assert box_from_legacy(legacy) == box
    assert Box.from_legacy(legacy) == box  # type: ignore[attr-defined]
    assert box.from_legacy(legacy) == box  # type: ignore[attr-defined]


@skip_no_legacy
def test_coerce_legacy_bbox() -> None:
    """Only an `lsst.geom.Box2I` is converted."""
    box = Box.factory[3:6, -2:1]
    legacy = lsst.geom.Box2I(lsst.geom.Point2I(-2, 3), lsst.geom.Extent2I(3, 3))
    assert coerce_legacy_bbox(legacy) == box
    assert coerce_legacy_bbox(box) is NotImplemented
    assert coerce_legacy_bbox("3:6, -2:1") is NotImplemented


@skip_no_legacy
def test_butler_read_accepts_a_legacy_bbox() -> None:
    """A butler read of a tadpl type takes an `lsst.geom.Box2I` as its
    ``bbox`` parameter.
    """
    rng = np.random.default_rng(17)
    image = Image(rng.normal(size=(12, 10)).astype(np.float32), bbox=Box.factory[5:17, -3:7])
    box = Box.factory[8:12, 0:4]
    with RoundtripFits(image, storage_class="ImageV2") as roundtrip:
        if roundtrip.butler is None:
            pytest.skip("Read parameters are only converted by the butler formatter.")
        from_legacy_box = roundtrip.get(bbox=box.to_legacy())  # type: ignore[attr-defined]
        from_box = roundtrip.get(bbox=box)
    assert from_legacy_box.bbox == box
    np.testing.assert_array_equal(from_legacy_box.array, image[box].array)
    np.testing.assert_array_equal(from_legacy_box.array, from_box.array)
