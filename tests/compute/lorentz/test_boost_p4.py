# Copyright (c) 2019, Saransh Chopra, Henry Schreiner, Eduardo Rodrigues, Jonas Eschle, and Jim Pivarski.
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/vector for details.

from __future__ import annotations

import math

import numpy
import pytest

import vector
import vector.backends.numpy
import vector.backends.object


def test():
    vec = vector.backends.object.VectorObject4D(
        azimuthal=vector.backends.object.AzimuthalObjectXY(1, 2),
        longitudinal=vector.backends.object.LongitudinalObjectZ(3),
        temporal=vector.backends.object.TemporalObjectT(4),
    )
    p4 = vector.backends.object.MomentumObject4D(
        azimuthal=vector.backends.object.AzimuthalObjectXY(5, 6),
        longitudinal=vector.backends.object.LongitudinalObjectZ(7),
        temporal=vector.backends.object.TemporalObjectT(15),
    )
    out = vec.boost_p4(p4)
    assert out.x == pytest.approx(3.5537720741941676)
    assert out.y == pytest.approx(5.0645264890330015)
    assert out.z == pytest.approx(6.575280903871835)
    assert out.t == pytest.approx(9.138547120755076)

    for t1 in (
        "xyzt",
        "xythetat",
        "xyetat",
        "rhophizt",
        "rhophithetat",
        "rhophietat",
        "xyztau",
        "xythetatau",
        "xyetatau",
        "rhophiztau",
        "rhophithetatau",
        "rhophietatau",
    ):
        for t2 in (
            "xyzt",
            "xythetat",
            "xyetat",
            "rhophizt",
            "rhophithetat",
            "rhophietat",
            "xyztau",
            "xythetatau",
            "xyetatau",
            "rhophiztau",
            "rhophithetatau",
            "rhophietatau",
        ):
            tvec, tp4 = getattr(vec, "to_" + t1)(), getattr(p4, "to_" + t2)()
            out = tvec.boost_p4(tp4)
            assert out.x == pytest.approx(3.5537720741941676)
            assert out.y == pytest.approx(5.0645264890330015)
            assert out.z == pytest.approx(6.575280903871835)
            assert out.t == pytest.approx(9.138547120755076)


def test_spacelike():
    vec = vector.obj(x=1.0, y=2.0, z=3.0, t=10.0)
    p4 = vector.obj(x=5.0, y=6.0, z=7.0, t=3.0)
    assert p4.tau < 0

    for t1 in (
        "xyzt",
        "xythetat",
        "xyetat",
        "rhophizt",
        "rhophithetat",
        "rhophietat",
        "xyztau",
        "xythetatau",
        "xyetatau",
        "rhophiztau",
        "rhophithetatau",
        "rhophietatau",
    ):
        for t2 in (
            "xyzt",
            "xythetat",
            "xyetat",
            "rhophizt",
            "rhophithetat",
            "rhophietat",
            "xyztau",
            "xythetatau",
            "xyetatau",
            "rhophiztau",
            "rhophithetatau",
            "rhophietatau",
        ):
            tvec, tp4 = getattr(vec, "to_" + t1)(), getattr(p4, "to_" + t2)()
            out = tvec.boost_p4(tp4)
            assert math.isnan(out.x)
            assert math.isnan(out.y)
            assert math.isnan(out.z)
            assert math.isnan(out.t)

    va = vector.array({"px": [1.0], "py": [2.0], "pz": [3.0], "E": [10.0]})
    p4a = vector.array({"px": [5.0], "py": [0.0], "pz": [0.0], "mass": [-4.0]})
    out_a = va.boost_p4(p4a)
    assert numpy.all(numpy.isnan(out_a.px))
    assert numpy.all(numpy.isnan(out_a.py))
    assert numpy.all(numpy.isnan(out_a.pz))
    assert numpy.all(numpy.isnan(out_a.E))
    out_cm = va.boostCM_of_p4(p4a)
    assert numpy.all(numpy.isnan(out_cm.px))
    assert numpy.all(numpy.isnan(out_cm.E))
