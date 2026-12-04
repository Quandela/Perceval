# MIT License
#
# Copyright (c) 2022 Quandela
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# As a special exception, the copyright holders of exqalibur library give you
# permission to combine exqalibur with code included in the standard release of
# Perceval under the MIT license (or modified versions of such code). You may
# copy and distribute such a combined system following the terms of the MIT
# license for both exqalibur and Perceval. This exception for the usage of
# exqalibur is limited to the python bindings used by Perceval.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import random

import pytest
from pathlib import Path
from collections import Counter

from perceval import Circuit, P, BasicState, pdisplay, Matrix, BackendFactory, Processor, Experiment, NoiseModel
from perceval.rendering.pdisplay import pdisplay_circuit, pdisplay_matrix
from perceval.rendering.format import Format
from perceval.utils import InterferometerShape
import perceval.algorithm as algo
import perceval.components.unitary_components as comp
from .._test_utils import strip_line_12, assert_circuits_eq
import sympy as sp
import numpy as np


def test_helloword():
    c = comp.BS()
    assert c.m == 2
    definition = c.definition()
    assert strip_line_12(pdisplay_matrix(definition)) == strip_line_12("""
            ⎡exp(I*(phi_tl + phi_tr))*cos(theta/2)    I*exp(I*(phi_bl + phi_tr))*sin(theta/2)⎤
            ⎣I*exp(I*(phi_br + phi_tl))*sin(theta/2)  exp(I*(phi_bl + phi_br))*cos(theta/2)  ⎦
    """)
    expected = [P(name='theta', value=sp.pi/2, min_v=0, max_v=4*sp.pi),
                P(name='phi_tl', value=0, min_v=0, max_v=2*sp.pi),
                P(name='phi_bl', value=0, min_v=0, max_v=2*sp.pi),
                P(name='phi_tr', value=0, min_v=0, max_v=2*sp.pi),
                P(name='phi_br', value=0, min_v=0, max_v=2*sp.pi),
                ]
    for p_res, p_exp in zip(c.get_parameters(True), expected):
        assert str(p_res) == str(p_exp)
    assert c.U.is_unitary()
    for backend_name in ["SLOS", "Naive"]:
        backend = BackendFactory.get_backend(backend_name)
        backend.set_circuit(c)
        expected_outputs = {
            BasicState("|0,1>"): 0.5,
            BasicState("|1,0>"): 0.5
        }
        input_state = BasicState("|0,1>")
        backend.set_input_state(input_state)
        bsd = backend.prob_distribution()
        for output_state, p in bsd.items():
            assert output_state in expected_outputs
            assert pytest.approx(expected_outputs[output_state]) == p
            assert pytest.approx(expected_outputs[output_state]) == backend.probability(output_state)
        assert len(bsd) == len(expected_outputs)
        p = Processor(backend_name, c)
        ca = algo.Analyzer(p,
                           [BasicState([0, 1]), BasicState([1, 0]), BasicState([1, 1])],  # the input states
                           "*"  # all possible output states that can be generated with 1 or 2 photons
                           )

        b01 = BasicState("|0,1>")
        b10 = BasicState("|1,0>")
        b20 = BasicState("|2,0>")
        b11 = BasicState("|1,1>")
        b02 = BasicState("|0,2>")

        # test if the input & output states are the same
        input_states = [b01, b11, b10]
        output_states = [b01, b10, b20, b11, b02]

        assert Counter(ca.input_states_list) == Counter(input_states)
        assert Counter(ca.output_states_list) == Counter(output_states)

        # test if it's this distribution:
        # +-------+-------+-------+-------+-------+-------+
        # |       | |0,1> | |1,0> | |2,0> | |1,1> | |0,2> |
        # +-------+-------+-------+-------+-------+-------+
        # | |0,1> |  1/2  |  1/2  |   0   |   0   |   0   |
        # | |1,0> |  1/2  |  1/2  |   0   |   0   |   0   |
        # | |1,1> |   0   |   0   |  1/2  |   0   |  1/2  |
        # +-------+-------+-------+-------+-------+-------+

        input_states_dict = {elem: i for i, elem in enumerate(ca.input_states_list)}
        output_states_dict = {elem: i for i, elem in enumerate(ca.output_states_list)}

        assert ca.distribution[input_states_dict[b01]][output_states_dict[b01]] == pytest.approx(1 / 2)
        assert ca.distribution[input_states_dict[b01]][output_states_dict[b10]] == pytest.approx(1 / 2)
        assert ca.distribution[input_states_dict[b01]][output_states_dict[b20]] == pytest.approx(0)
        assert ca.distribution[input_states_dict[b01]][output_states_dict[b11]] == pytest.approx(0)
        assert ca.distribution[input_states_dict[b01]][output_states_dict[b02]] == pytest.approx(0)

        assert ca.distribution[input_states_dict[b10]][output_states_dict[b01]] == pytest.approx(1 / 2)
        assert ca.distribution[input_states_dict[b10]][output_states_dict[b10]] == pytest.approx(1 / 2)
        assert ca.distribution[input_states_dict[b10]][output_states_dict[b20]] == pytest.approx(0)
        assert ca.distribution[input_states_dict[b10]][output_states_dict[b11]] == pytest.approx(0)
        assert ca.distribution[input_states_dict[b10]][output_states_dict[b02]] == pytest.approx(0)

        assert ca.distribution[input_states_dict[b11]][output_states_dict[b01]] == pytest.approx(0)
        assert ca.distribution[input_states_dict[b11]][output_states_dict[b10]] == pytest.approx(0)
        assert ca.distribution[input_states_dict[b11]][output_states_dict[b20]] == pytest.approx(1 / 2)
        assert ca.distribution[input_states_dict[b11]][output_states_dict[b11]] == pytest.approx(0)
        assert ca.distribution[input_states_dict[b11]][output_states_dict[b02]] == pytest.approx(1 / 2)


def test_empty_circuit():
    c = Circuit(4)
    m = c.compute_unitary()
    assert m.shape == (4, 4)
    assert np.allclose(m, Matrix.eye(4))
    assert pdisplay_circuit(c).replace(" ", "") == """

0:────:0 (depth 0)


1:────:1 (depth 0)


2:────:2 (depth 0)


3:────:3 (depth 0)

""".replace(" ", "")


def test_bs_symbolic_unitary():
    phi_tl = P("phi")
    theta = P("theta")
    bs = comp.BS(theta=theta, phi_tl=phi_tl)
    assert strip_line_12(pdisplay_matrix(bs.compute_unitary(use_symbolic=True))) == strip_line_12("""
            ⎡exp(I*phi)*cos(theta/2)    I*sin(theta/2)⎤
            ⎣I*exp(I*phi)*sin(theta/2)  cos(theta/2)  ⎦""")


def test_bs_u():
    bs = comp.BS()
    assert pdisplay_matrix(bs.U) == "⎡sqrt(2)/2    sqrt(2)*I/2⎤\n⎣sqrt(2)*I/2  sqrt(2)/2  ⎦"

    bs = comp.BS(theta=comp.BS.r_to_theta(1))
    assert pdisplay_matrix(bs.U) == "⎡1  0⎤\n⎣0  1⎦"

    bs = comp.BS(theta=comp.BS.r_to_theta(0))
    assert pdisplay_matrix(bs.U) == "⎡0  I⎤\n⎣I  0⎦"


def test_symbolic_theta_in_beam_splitter():
    theta = P("theta0")
    bs = comp.BS(theta=theta)
    with pytest.raises(AssertionError):  # Cannot request a numeric matrix with variable parameters
        bs.compute_unitary(use_symbolic=False)
    assert pdisplay_matrix(bs.compute_unitary(use_symbolic=True)) == strip_line_12("""
            ⎡cos(theta0/2)    I*sin(theta0/2)⎤
            ⎣I*sin(theta0/2)  cos(theta0/2)  ⎦""")


def test_double_parameter_ok():
    phi1 = P("phi")
    comp.BS(phi_tl=phi1, phi_bl=phi1)


def test_double_parameter_dup():
    phi1 = P("phi")
    phi2 = P("phi")
    with pytest.raises(RuntimeError):  # Exception should be raised for two parameters with same name
        comp.BS(phi_tr=phi1, phi_bl=phi2)


def test_double_parameter_dup_multi():
    phi1 = P("phi")
    phi2 = P("phi")
    with pytest.raises(RuntimeError):  # Exception should have been generated for two parameters with same name
        comp.BS(phi_tr=phi1) // comp.BS(phi_tl=phi2)


def test_build_composition():
    a = comp.BS()
    b = comp.BS()
    c = a // b
    assert pdisplay_matrix(c.U) == "⎡0  I⎤\n⎣I  0⎦"


def test_build_composition_2():
    c = comp.BS() // comp.PS(phi=sp.pi/2)
    assert pdisplay_matrix(c.U) == "⎡sqrt(2)*I/2  -sqrt(2)/2⎤\n⎣sqrt(2)*I/2  sqrt(2)/2 ⎦"


def test_build_composition_3():
    c = comp.BS() // (0, comp.PS(phi=sp.pi/2))
    assert pdisplay_matrix(c.U) == "⎡sqrt(2)*I/2  -sqrt(2)/2⎤\n⎣sqrt(2)*I/2  sqrt(2)/2 ⎦"


def test_build_composition_4():
    c = comp.BS() // (1, comp.PS(phi=sp.pi/2))
    assert pdisplay_matrix(c.U) == "⎡sqrt(2)/2   sqrt(2)*I/2⎤\n⎣-sqrt(2)/2  sqrt(2)*I/2⎦"


def test_out_of_bound_composition():
    with pytest.raises(AssertionError):
        comp.BS() // (1, comp.BS())  # Cannot add a 2-mode component on a 2-mode circuit, starting from mode 1
    with pytest.raises(AssertionError):
        comp.BS().add(1, comp.BS())


def test_unitary_component():
    non_unitary_matrix = Matrix([[1, 2], [3, 4]])
    with pytest.raises(AssertionError):
        comp.Unitary(non_unitary_matrix)

    odd_size_matrix = Matrix.random_unitary(5)
    with pytest.raises(AssertionError):
        # In case the unitary component is polarized, the unitary matrix size must be even
        comp.Unitary(odd_size_matrix, use_polarization=True)

    unitary = comp.Unitary(odd_size_matrix)
    assert (unitary.U == odd_size_matrix).all()


def test_unitary_inverse():
    """
    Testing vertical inversion can be performed by applying a m:-1:0 permutation on the right and on the left of the
    inverted circuit. The resulting circuit has to be equivalent to the input circuit.
    """
    size = 4
    perm_tester = comp.PERM(list(range(size-1, -1, -1)))
    input_component = comp.Unitary(Matrix.random_unitary(size))
    inverted_component = comp.Unitary(input_component.U)
    inverted_component.inverse(v=True)
    test_circuit = Circuit(size)\
        .add(0, perm_tester)\
        .add(0, inverted_component)\
        .add(0, perm_tester)
    assert np.array_equal(input_component.U, test_circuit.U)

    # Test v and h inversion interaction (the order should have no impact on the result)
    u1 = comp.Unitary(Matrix.random_unitary(size))
    u2 = comp.Unitary(U=u1.U)
    u1.inverse(h=True)
    u1.inverse(v=True)
    u2.inverse(v=True)
    u2.inverse(h=True)
    assert np.allclose(u1.U, u2.U, atol=1e-12)


@pytest.mark.parametrize("convention", [comp.BSConvention.Rx, comp.BSConvention.Ry, comp.BSConvention.H])
def test_bs_inverse_unitary_identities(convention):
    flip = np.array([[0, 1], [1, 0]], dtype=complex)
    bs_orig = comp.BS(theta=0.73, phi_tl=0.31, phi_bl=0.57, phi_tr=1.13, phi_br=1.91, convention=convention)
    u = np.asarray(bs_orig.compute_unitary(use_symbolic=False), dtype=complex)

    # Horizontal inversion: U_h == U^\dagger (so U_h @ U == I)
    bs_h = bs_orig.copy()
    bs_h.inverse(h=True)
    u_h = np.asarray(bs_h.compute_unitary(use_symbolic=False), dtype=complex)
    assert np.allclose(u_h @ u, np.eye(2), atol=1e-12)
    assert np.allclose(u_h, u.conj().T, atol=1e-12)

    # Vertical inversion: U_v == F @ U @ F
    bs_v = bs_orig.copy()
    bs_v.inverse(v=True)
    u_v = np.asarray(bs_v.compute_unitary(use_symbolic=False), dtype=complex)
    assert np.allclose(u_v, flip @ u @ flip, atol=1e-12)

    # Combined vertical + horizontal inversion: U_vh == (F @ U @ F)^\dagger == F @ U^\dagger @ F
    bs_vh = bs_orig.copy()
    bs_vh.inverse(v=True, h=True)
    u_vh = np.asarray(bs_vh.compute_unitary(use_symbolic=False), dtype=complex)
    assert np.allclose(u_vh, (flip @ u @ flip).conj().T, atol=1e-12)

    # Double inversion restores the original unitary
    bs_vh.inverse(v=True, h=True)
    assert np.allclose(np.asarray(bs_vh.compute_unitary(use_symbolic=False), dtype=complex), u, atol=1e-12)


@pytest.mark.parametrize("convention", [comp.BSConvention.Rx, comp.BSConvention.Ry, comp.BSConvention.H])
def test_bs_inverse_symbolic(convention):
    flip = np.array([[0, 1], [1, 0]], dtype=complex)
    values = {"t": 0.73, "ptl": 0.31, "pbl": 0.57, "ptr": 1.13, "pbr": 1.91}

    def make_sym_circuit():
        return Circuit(2) // comp.BS(
            theta=P("t"), phi_tl=P("ptl"), phi_bl=P("pbl"), phi_tr=P("ptr"), phi_br=P("pbr"),
            convention=convention,
        )

    c_ref = make_sym_circuit()
    c_ref.assign(values)
    u = np.asarray(c_ref.compute_unitary(use_symbolic=False), dtype=complex)

    for v, h, expected in [
        (False, True, u.conj().T),
        (True, False, flip @ u @ flip),
        (True, True, (flip @ u @ flip).conj().T),
    ]:
        c = make_sym_circuit()
        c.inverse(v=v, h=h)
        c.assign(values)
        u_inv = np.asarray(c.compute_unitary(use_symbolic=False), dtype=complex)
        assert np.allclose(u_inv, expected, atol=1e-12)
        c.inverse(v=v, h=h)
        u_restored = np.asarray(c.compute_unitary(use_symbolic=False), dtype=complex)
        assert np.allclose(u_restored, u, atol=1e-12)


def test_iterator():
    c = Circuit(3)
    comps = [(0, 1), (1, 2), (0, 1)]
    for k in range(len(comps)):
        c.add(comps[k], comp.BS(theta=1/(k+1)))

    d = Circuit(4)
    d.add((0, 1, 2), c, merge=False)
    d.add((2, 3), comp.BS(theta=1/4))
    comps.append((2, 3))

    l_comp = list(d.__iter__())

    assert len(l_comp) == 4
    for i in range(4):
        assert float(l_comp[i][1].param("theta")) == 1/(i+1) and l_comp[i][0] == comps[i]


def _generate_simple_circuit():
    return (comp.Unitary(U=Matrix.random_unitary(3), name="U1")
            // (0, comp.PS(sp.pi / 2))
            // comp.Unitary(U=Matrix.random_unitary(3), name="U2"))


def test_visualization_ucircuit(capfd):
    c = _generate_simple_circuit()
    pdisplay(c, output_format=Format.TEXT)
    out, err = capfd.readouterr()
    assert out.strip() == """
    ╭─────╮╭───────────╮╭─────╮
0:──┤U1   ├┤PS phi=pi/2├┤U2   ├──:0 (depth 3)
    │     │╰───────────╯│     │
    │     │             │     │
1:──┤     ├─────────────┤     ├──:1 (depth 2)
    │     │             │     │
    │     │             │     │
2:──┤     ├─────────────┤     ├──:2 (depth 2)
    ╰─────╯             ╰─────╯
""".strip()


def test_visualization_barrier(capfd):
    u = comp.Unitary(U=Matrix.random_unitary(2), name="U")
    c = Circuit(4) // u @ (2, u) // (1, u) @ u
    assert c[0, 1].describe() == "Barrier(4)"
    pdisplay(c, output_format=Format.TEXT)
    out, err = capfd.readouterr()
    ascii_representation = """
     ╭─────╮  ║                  ║  ╭─────╮\n""" +\
"0:──┤U    ├──║──────────────────║──┤U    ├──:0 (depth 2)\n" +\
"    │     │  ║                  ║  │     │\n" +\
"    │     │  ║         ╭─────╮  ║  │     │\n" +\
"1:──┤     ├──║─────────┤U    ├──║──┤     ├──:1 (depth 3)\n" +\
"    ╰─────╯  ║         │     │  ║  ╰─────╯\n" +\
"             ║  ╭─────╮│     │  ║         \n" +\
"2:───────────║──┤U    ├┤     ├──║───────────:2 (depth 2)\n"+\
"             ║  │     │╰─────╯  ║         \n"+\
"             ║  │     │         ║         \n"+\
"3:───────────║──┤     ├─────────║───────────:3 (depth 1)\n"+\
"             ║  ╰─────╯         ║         "
    assert out.strip() == ascii_representation.strip()


TEST_DATA_DIR = Path(__file__).resolve().parent.parent / 'data'


@pytest.mark.long_test
def test_depths_ncomponents():
    assert comp.PS(0).depths() == [1]
    assert comp.PS(0).ncomponents() == 1
    c = _generate_simple_circuit()
    assert c.depths() == [3, 2, 2]
    assert c.ncomponents() == 3
    with open(TEST_DATA_DIR / 'u_random_8', "r") as f:
        m = Matrix(f)
        ub = (Circuit(2)
              // comp.BS()
              // (0, comp.PS(phi=P("φ_a")))
              // comp.BS()
              // (0, comp.PS(phi=P("φ_b"))))
        c1 = Circuit.decomposition(m, ub, shape=InterferometerShape.TRIANGLE)
        assert c1 is not None and c1.depths() == [28, 38, 32, 26, 20, 14, 8, 2]
        assert c1.ncomponents() == 112


def test_reflexivity():
    c = comp.BS(theta=comp.BS.r_to_theta(1/3), convention=comp.BSConvention.H)
    assert pytest.approx(c.compute_unitary(use_symbolic=False)[0, 0]) == np.sqrt(1/3)


def test_getitem1_index():
    c = Circuit(2) // comp.BS() // comp.PS(P("phi1")) // comp.BS() // comp.PS(P("phi2"))
    with pytest.raises(IndexError):
        _ = c[0, 5]
    with pytest.raises(ValueError):
        _ = c[-1]
    with pytest.raises(IndexError):
        _ = c[4, 0]


def test_getitem2_value():
    c = Circuit(2) // comp.BS.H(theta=P("thet0")) // comp.PS(P("phi1")) // comp.BS.H() // comp.PS(P("phi2"))
    assert c[0, 0].describe() == "BS.H(theta=thet0)"
    assert c[0, 1].describe() == "PS(phi=phi1)"


def test_getitem3_parameter():
    c = Circuit(2) // comp.BS.H() // comp.PS(P("phi1")) // comp.BS.H() // comp.PS(P("phi2"))
    assert c.getitem((0, 0), True).describe() == "PS(phi=phi1)"


def test_describe():
    assert comp.BS().describe() == "BS.Rx()"
    assert comp.BS.Rx().describe() == "BS.Rx()"
    assert comp.BS.Ry().describe() == "BS.Ry()"
    assert comp.BS.H().describe() == "BS.H()"
    assert comp.BS.H(theta=1.07).describe() == "BS.H(theta=1.07)"
    assert comp.BS.H(theta=1.07, phi_br=0.2687).describe() == "BS.H(theta=1.07, phi_br=0.2687)"
    assert comp.BS.H(theta=P("my_var")).describe() == "BS.H(theta=my_var)"
    param = P("my_var2")
    param.set_value(1.097)
    assert comp.BS.H(theta=param).describe() == "BS.H(theta=1.097)"
    assert comp.PS(0).describe() == "PS(phi=0)"
    assert comp.PERM([1, 2, 3, 0]).describe() == "PERM([1, 2, 3, 0])"


def test_copy():
    # Test with numerical values
    c = Circuit(2) // comp.BS.H() // comp.PS(0.3) // comp.BS.H() // comp.PS(0.8)
    c_copy = c.copy()
    assert_circuits_eq(c, c_copy)
    assert c is not c_copy

    # Test with Parameters without values
    c = Circuit(2) // comp.BS.H() // comp.PS(P("phi1")) // comp.BS.H() // comp.PS(P("phi2"))
    c_copy = c.copy()
    assert_circuits_eq(c, c_copy)

    # Test with parameters with values
    c.param('phi1').set_value(0.4)
    c.param('phi2').set_value(0.6)
    c_copy = c.copy()
    assert_circuits_eq(c, c_copy)

    # Test with Expressions without values
    c = Circuit(2) // comp.BS.H() // comp.PS(P("phi1") + P("phi11")) // comp.BS.H() // comp.PS(P("phi2") * P("phi21"))
    c_copy = c.copy()
    assert_circuits_eq(c, c_copy)

    # Test with Expressions with values
    c = Circuit(2) // comp.BS.H() // comp.PS(P("phi1") + P("phi11")) // comp.BS.H() // comp.PS(P("phi2") * P("phi21"))
    c.param('phi1').set_value(0.4)
    c.param('phi11').set_value(0.5)
    c.param('phi2').set_value(0.6)
    c.param('phi21').set_value(0.7)
    c_copy = c.copy()
    assert_circuits_eq(c, c_copy)

    # Test with repeated Parameter
    phi = P("phi")
    c = Circuit(2) // comp.BS.H() // comp.PS(phi) // comp.BS.H() // comp.PS(phi)
    c_copy = c.copy()
    assert_circuits_eq(c, c_copy)

    assert len(c_copy.vars) == 1
    assert next(iter(c_copy.vars)) is not phi  # Check that the parameter has effectively been copied

    phi.set_value(0.5)
    assert not c_copy.defined, "Parameters have not been copied"
    c_copy = c.copy()
    assert_circuits_eq(c, c_copy)

    # All combined
    phi = P("phi")
    phi.set_value(0.5)
    phi2 = P("phi2")
    phi3 = P("phi3")
    phi3.set_value(1.2)
    c = (Circuit(2) // comp.BS.H(P("theta1")) // comp.PS(phi + phi3) // comp.BS.H(0.67) // comp.PS(phi2 * P("phi21"))
        // comp.BS.H(phi)) // comp.PS(phi2)

    c_copy = c.copy()
    assert_circuits_eq(c, c_copy)


def test_phase_noise():
    phase = 0.4
    circuit = comp.PS(0.4)

    rng = random.Random(42)
    circuit.apply_phase_noise(0.1, 0, rng)

    assert - 0.1 <= float(circuit.param("phi")) - phase <= 0.1
    assert float(circuit.param("phi")) != phase

    rng = random.Random(42)
    circuit2 = comp.PS(0.4)
    circuit2.apply_phase_noise(0.1, 0, rng)

    assert float(circuit2.param("phi")) == float(circuit.param("phi"))

    circuit = comp.PS(0.775)
    circuit.apply_phase_noise(0, 0.25)
    assert pytest.approx(float(circuit.param("phi"))) == 0.75


def test_has_phase_noise():
    def phase(experiment):
        return [float(c.param("phi")) for _, c in experiment.unitary_circuit() if isinstance(c, comp.PS)][0]

    e = Experiment(Circuit(2) // comp.BS() // (1, comp.PS(0.4)) // comp.BS())

    # No phase noise
    assert not e.has_phase_noise()
    assert not e.has_phase_noise(NoiseModel(brightness=0.9, indistinguishability=0.95))
    assert e.use_phase_noise() is not e  # use_phase_noise always returns a copy

    # Phase noise from the noise model
    for noise in [NoiseModel(phase_error=0.1), NoiseModel(phase_imprecision=0.3)]:
        assert e.has_phase_noise(noise)
        noisy_e = e.use_phase_noise(noise, seed=1)
        assert phase(e) == 0.4
        assert phase(noisy_e) != 0.4

    # Phase noise from a PS max_error
    assert Experiment(Circuit(2) // comp.BS() // (1, comp.PS(0.4, max_error=0.1))).has_phase_noise()
    assert Experiment(Circuit(2) // comp.BS() // (1, comp.PS(0.4, max_error=P("err")))).has_phase_noise()
    assert not Experiment(Circuit(2) // comp.BS() // (1, comp.PS(0.4, max_error=0))).has_phase_noise()
