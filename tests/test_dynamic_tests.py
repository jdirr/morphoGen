"""The curves of a dynamic mechanical analysis (`homogenization.dynamic_tests`): the materials
whose moduli are known in closed form come back in frequency and in time, curves that no linear
solid has are told apart, and the files are read."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import yaml

from morphogen.cli import main
from morphogen.homogenization import simulate_point
from morphogen.homogenization.dynamic_tests import DynamicTest, read_dynamic_test
from morphogen.homogenization.materials import Material

FREQUENCIES = np.logspace(-2, 2, 25)


def _solid(omega, relaxed=100.0, terms=((60.0, 0.003), (50.0, 0.1), (40.0, 4.0))):
    """The complex modulus of a generalized Maxwell solid."""
    iw = 1j * np.asarray(omega)
    return relaxed + sum(e * iw * tau / (1.0 + iw * tau) for e, tau in terms)


def _young(material, omega):
    """The complex Young's modulus of a material."""
    e, nu = material.young, material.poisson
    bulk, shear = e / (3.0 * (1.0 - 2.0 * nu)), e / (2.0 * (1.0 + nu))
    k, g = material.viscoelasticity.complex_moduli(omega, bulk, shear)
    return 9.0 * k * g / (3.0 * k + g)


def _test(values, **options):
    return DynamicTest(FREQUENCIES, values.real, values.imag, **options)


def test_moduli_of_a_solid():
    """The moduli of a solid agree, and the materials of both hypotheses give them back; the
    shear relaxation under a constant bulk modulus, that of the Poisson's ratio."""
    omega = 2.0 * math.pi * FREQUENCIES
    test = _test(_solid(omega))
    check = test.check(0.01)
    assert check.consistent and max(check.storage, check.loss) < 0.004 and "agree" in check.text()
    by_ratio = test.material(poisson=0.35)
    np.testing.assert_allclose(_young(by_ratio, omega), test.complex, rtol=4e-3)
    assert by_ratio.poisson == pytest.approx(0.35)
    shear, bulk = (sum(w for w, _ in t) for t in
                   (by_ratio.viscoelasticity.shear, by_ratio.viscoelasticity.bulk))  # fmt: skip
    assert shear == pytest.approx(bulk)
    by_bulk = test.material(bulk=2000.0)
    np.testing.assert_allclose(_young(by_bulk, omega), test.complex, rtol=4e-3)
    assert not by_bulk.viscoelasticity.bulk and by_bulk.fit["bulk"] is None
    assert by_bulk.young / (3.0 * (1.0 - 2.0 * by_bulk.poisson)) == pytest.approx(2000.0)
    # in shear, the same shear modulus; G and K in closed form at a constant ratio
    sheared = _test(_solid(omega) / 2.7, modulus="shear").material(poisson=0.35)
    assert sheared.young == pytest.approx(by_ratio.young)
    low, high = test.times
    assert low == pytest.approx(1 / omega[-1]) and high == pytest.approx(1 / omega[0])


def test_relaxation_in_time():
    """A strain held in tension: the stress of the material relaxes as the modulus of the solid
    whose complex modulus was measured, over the times that the measure covers."""
    terms = ((60.0, 0.02), (50.0, 1.0))
    values = _solid(2.0 * math.pi * FREQUENCIES, terms=terms)
    for options in ({"poisson": 0.3}, {"bulk": 1500.0}):
        material = _test(values).material(**options)
        hold = np.concatenate([[1e-7], np.logspace(-2.5, 1.0, 36)])
        path = {"times": [0.0, *hold], "increments": [1, 20] + [3] * 35,
                "strain": {"11": 1e-3}}  # fmt: skip
        out = simulate_point(material, path)
        exact = 1e-3 * (100.0 + sum(e * np.exp(-out.times / tau) for e, tau in terms))
        late = out.times > 3e-3
        assert late.sum() > 100
        np.testing.assert_allclose(out.stress[late, 0], exact[late], rtol=0.01)


def test_local_form_of_the_relations():
    """A storage modulus linear in the logarithm of the frequency: the loss modulus is π/2 times
    its slope, exactly; a fractional element of a small power, nearly."""
    omega = 2.0 * math.pi * FREQUENCIES
    flat = _test(200.0 + 10.0 * np.log(omega) + 5.0j * math.pi)
    np.testing.assert_allclose(flat.local_ratio(), 1.0, rtol=1e-9)
    assert flat.check(0.02).consistent
    power = 0.1
    glass = _test(80.0 * (1j * omega) ** power)
    slope = math.tan(0.5 * math.pi * power) / (0.5 * math.pi * power)
    np.testing.assert_allclose(glass.local_ratio()[1:-1], slope, rtol=2e-3)
    assert glass.check(0.02).consistent


def test_the_relaxed_modulus_is_extrapolated():
    """Moduli that still fall at the lowest frequency, with 1 % of noise: times a decade beyond
    the measure may leave nothing of the relaxed modulus; the default keeps it between the same
    bounds, and a material can be made."""
    omega = 2.0 * math.pi * FREQUENCIES
    exact = 80.0 * (1j * omega) ** 0.15
    rng = np.random.default_rng(3)
    left = {0.5: [], 1.0: []}
    for _ in range(12):
        noise = 1.0 + 0.01 * rng.standard_normal((2, len(omega)))
        test = _test(exact.real * noise[0] + 1j * exact.imag * noise[1])
        for beyond, out in left.items():
            out.append(test.series(beyond=beyond).relaxed / test.storage[0])
        assert test.material(poisson=0.4).viscoelasticity is not None
    assert 0.45 < min(left[0.5]) and max(left[0.5]) < 0.85
    assert max(left[1.0]) - min(left[1.0]) > 1.5 * (max(left[0.5]) - min(left[0.5]))


def test_curves_that_no_linear_solid_has():
    """A loss modulus half too large, one that does not vary where the storage modulus is flat, a
    storage modulus that falls with the frequency, the two columns exchanged."""
    omega = 2.0 * math.pi * FREQUENCIES
    good = _solid(omega)
    wrong = [
        good.real + 1.5j * good.imag,
        np.full(len(omega), 200.0) + 20.0j,
        good.real[::-1] + 1j * good.imag,
        good.imag + 1j * good.real,
    ]
    for values in wrong:
        check = _test(values).check(0.05)
        assert not check.consistent and "do not agree" in check.text()
    assert np.all(_test(wrong[1]).local_ratio() > 1e10)
    # noise of 1 % on both: not taken for a disagreement
    rng = np.random.default_rng(0)
    for _ in range(20):
        noise = 1.0 + 0.01 * rng.standard_normal((2, len(omega)))
        noisy = _test(good.real * noise[0] + 1j * good.imag * noise[1])
        assert noisy.check(0.05).consistent


def test_files_and_command_line(tmp_path, capsys):
    """The columns found by their names, the tangent of the angle, rad/s, decimal commas; the
    material written by ``morphogen dma`` is read back."""
    omega = 2.0 * math.pi * FREQUENCIES
    values = _solid(omega)
    path = tmp_path / "dma.csv"
    lines = ["Frequency (Hz),Storage modulus (MPa),Loss modulus (MPa)"]
    lines += [f"{f},{v.real},{v.imag}" for f, v in zip(FREQUENCIES, values, strict=True)]
    path.write_text("\n".join(lines))
    test = read_dynamic_test(path)
    np.testing.assert_allclose(test.complex, values)
    other = tmp_path / "tan.csv"
    lines = ["omega;T;E'';E'"] + [
        f"{w};25;{v.imag};{v.real}".replace(".", ",") for w, v in zip(omega, values, strict=True)
    ]
    other.write_text("\n".join(lines))
    np.testing.assert_allclose(read_dynamic_test(other).complex, values)
    np.testing.assert_allclose(read_dynamic_test(other).frequencies, FREQUENCIES)
    lines = ["freq\ttan delta\tE' (MPa)"]
    lines += [f"{f}\t{v.imag / v.real}\t{v.real}" for f, v in
              zip(FREQUENCIES, values, strict=True)]  # fmt: skip
    other.write_text("\n".join(lines))
    np.testing.assert_allclose(read_dynamic_test(other).complex, values)

    target = tmp_path / "out" / "material.yaml"
    command = ["dma", str(path), "--bulk", "2000"]
    assert main([*command, "-o", str(target)]) == 0
    assert "moduli agree" in capsys.readouterr().out
    law = Material.from_config(yaml.safe_load(target.read_text()))
    np.testing.assert_allclose(_young(law, omega), values, rtol=6e-3)
    assert main([*command, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["consistent"] is True and out["material"]["young"] == pytest.approx(law.young)
    assert main(["dma", str(path), "-o", str(target)]) != 0
    path.write_text("f,a,b\n1,2,3\n")
    with pytest.raises(ValueError, match="columns of names"):
        read_dynamic_test(path)


def test_refusals():
    f = [1.0, 2.0, 3.0]
    for args, message in (
        ((f[:2], [1, 2], [1, 1]), "three frequencies"),
        (([1, 1, 2], [1, 2, 3], [1, 1, 1]), "each once"),
        ((f, [1, -2, 3], [1, 1, 1]), "positive storage"),
        ((f, [1, math.nan, 3], [1, 1, 1]), "finite"),
    ):
        with pytest.raises(ValueError, match=message):
            DynamicTest(*args)
    test = DynamicTest(f, [10.0, 10.5, 11.0], [1.0, 1.0, 1.0])
    for options, message in (
        ({}, "constant poisson"),
        ({"poisson": 0.3, "bulk": 1.0}, "constant poisson"),
        ({"poisson": 0.5}, "0.5"),
        ({"bulk": 3.0}, "above a third"),
    ):
        with pytest.raises(ValueError, match=message):
            test.material(**options)
    with pytest.raises(ValueError, match="modulus"):
        DynamicTest(f, [1, 2, 3], [1, 1, 1], modulus="bulk")
    liquid = 1j * np.array(f) * 2 * math.pi * 0.05 / (1 + 1j * np.array(f) * 2 * math.pi * 0.05)
    with pytest.raises(ValueError, match="relaxes to zero"):
        DynamicTest(f, liquid.real, liquid.imag).material(poisson=0.4)
