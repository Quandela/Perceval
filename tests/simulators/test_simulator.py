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

import math

from flaky import flaky
import pytest

from perceval import catalog, NoisyFockState
from perceval.backends import AStrongSimulationBackend, SLAPBackend, SLOSBackend
from perceval.simulators import ExqaliburSimulator, Simulator
from perceval.components import Circuit, BS, PS, Source, unitary_components
from perceval.utils import BasicState, BSDistribution, StateVector, SVDistribution, PostSelect, Matrix, DensityMatrix

from .._test_utils import assert_sv_close, assert_svd_close


class MockBackend(AStrongSimulationBackend):

    @property
    def name(self) -> str:
        return "Mock"

    def prob_amplitude(self, output_state: BasicState) -> complex:
        return 0

    def prob_distribution(self) -> BSDistribution:
        n = self._input_state.n
        m = self._input_state.m
        output_state = [0]*m
        output_state[(n-1) % m] = n
        return BSDistribution(BasicState(output_state))

    def evolve(self) -> StateVector:
        n = self._input_state.n
        m = self._input_state.m
        output_state = [0] * m
        output_state[(n-1) % m] = n
        return StateVector(output_state)


def test_simulator_probs_mock():
    input_state = BasicState([1,1,1])
    simulator = Simulator(MockBackend())
    simulator.set_circuit(Circuit(3))
    output_dist = simulator.probs(input_state)
    assert len(output_dist) == 1
    assert list(output_dist.keys())[0] == BasicState([0, 0, 3])
    assert simulator.DEBUG_evolve_count == 1

    input_state = BasicState('|{1},{2},{3}>')
    output_dist = simulator.probs(input_state)
    assert len(output_dist) == 1
    assert list(output_dist.keys())[0] == BasicState([3, 0, 0])
    assert simulator.DEBUG_evolve_count == 4

    input_state = BasicState('|{1}{2}{3},0,0>')
    output_dist = simulator.probs(input_state)
    assert len(output_dist) == 1
    assert list(output_dist.keys())[0] == BasicState([3, 0, 0])
    assert simulator.DEBUG_evolve_count == 4


def test_simulator_probs_svd_indistinguishable():
    svd = SVDistribution()
    svd[StateVector([1,0]) + StateVector([0,1])] = 0.3
    svd[StateVector([1,1]) + 1j*StateVector([0,1])] = 0.3
    svd[StateVector('|2,0>') + StateVector([1,1])] = 0.4
    simulator = Simulator(SLOSBackend())
    simulator.set_circuit(BS())
    res = simulator.probs_svd(svd)['results']
    assert len(res) == 5
    assert res[BasicState("|1,0>")] == pytest.approx(0.225)
    assert res[BasicState("|0,1>")] == pytest.approx(0.225)
    assert res[BasicState("|2,0>")] == pytest.approx(0.225)
    assert res[BasicState("|0,2>")] == pytest.approx(0.225)
    assert res[BasicState("|1,1>")] == pytest.approx(0.1)

    # remove the |0, 1> state from the second sv, and the first sv
    simulator.set_min_detected_photons_filter(2)
    res = simulator.probs_svd(svd)
    assert res["global_perf"] == pytest.approx(0.55)
    assert len(res["results"]) == 3


def test_simulator_probs_svd_distinguishable():
    in_svd = SVDistribution({
        StateVector(BasicState('|{0}{1},{0}>')): 1
    })
    circuit = BS.H(theta=BS.r_to_theta(0.4))
    sim = Simulator(SLOSBackend())
    sim.set_circuit(circuit)
    res = sim.probs_svd(in_svd)['results']
    assert len(res) == 4
    assert res[BasicState("|3,0>")] == pytest.approx(0.192)
    assert res[BasicState("|2,1>")] == pytest.approx(0.304)
    assert res[BasicState("|1,2>")] == pytest.approx(0.216)
    assert res[BasicState("|0,3>")] == pytest.approx(0.288)


def test_simulator_probs_svd_superposed():
    superposed_state = StateVector(NoisyFockState("|0,{0},{1},0>")) + StateVector(NoisyFockState("|0,{1},{0},0>"))
    in_svd = SVDistribution({superposed_state: 1})
    circuit = Circuit(4)
    circuit.add(1, BS.H()).add(0, BS.H(BS.r_to_theta(1/3), phi_tl=-math.pi / 2, phi_bl=math.pi, phi_tr=math.pi / 2))
    circuit.add(2, BS.H(BS.r_to_theta(1/3))).add(1, BS.H())
    sim = Simulator(SLOSBackend())
    sim.set_circuit(circuit)
    res = sim.probs_svd(in_svd)['results']
    assert len(res) == 7
    assert res[BasicState("|2,0,0,0>")] == pytest.approx(2/9)
    assert res[BasicState("|0,0,0,2>")] == pytest.approx(2/9)
    assert res[BasicState("|1,0,1,0>")] == pytest.approx(1/9)
    assert res[BasicState("|1,1,0,0>")] == pytest.approx(1/9)
    assert res[BasicState("|0,1,1,0>")] == pytest.approx(1/9)
    assert res[BasicState("|0,1,0,1>")] == pytest.approx(1/9)
    assert res[BasicState("|0,0,1,1>")] == pytest.approx(1/9)


def test_simulator_probs_distinguishable():
    in_state = BasicState('|{0}{1},{0}>')
    circuit = BS.H(theta=BS.r_to_theta(0.4))
    sim = Simulator(SLOSBackend())
    sim.set_circuit(circuit)
    res = sim.probs(in_state)
    assert len(res) == 4
    assert res[BasicState("|3,0>")] == pytest.approx(0.192)
    assert res[BasicState("|2,1>")] == pytest.approx(0.304)
    assert res[BasicState("|1,2>")] == pytest.approx(0.216)
    assert res[BasicState("|0,3>")] == pytest.approx(0.288)


def test_simulator_probs_postselection():
    input_state = BasicState([1, 1, 1])
    ps = PostSelect("[2] < 2")  # At most 1 photon on mode #2
    simulator = Simulator(MockBackend())
    simulator.set_postselection(ps)
    simulator.set_circuit(Circuit(3))

    output_dist = simulator.probs(input_state)

    assert len(output_dist) == 0
    assert simulator.logical_perf == pytest.approx(0)

    input_state = BasicState('|{1},{2},{3}>')
    output_dist = simulator.probs(input_state)
    assert len(output_dist) == 1
    assert list(output_dist.keys())[0] == BasicState([3, 0, 0])
    assert simulator.logical_perf == pytest.approx(1)

    input_state = BasicState('|{1}{2}{3},0,0>')
    output_dist = simulator.probs(input_state)
    assert len(output_dist) == 1
    assert list(output_dist.keys())[0] == BasicState([3, 0, 0])
    assert simulator.logical_perf == pytest.approx(1)


def test_simulator_probampli():
    input_state = BasicState("|{0},{1}>")
    simulator = Simulator(SLOSBackend())
    simulator.set_circuit(BS())
    assert simulator.prob_amplitude(input_state, BasicState("|{0}{1},0>")) == pytest.approx(0.5j)
    assert simulator.prob_amplitude(input_state, BasicState("|0,{0}{1}>")) == pytest.approx(0.5j)
    assert simulator.prob_amplitude(input_state, BasicState("|{0},{1}>")) == pytest.approx(0.5)
    assert simulator.prob_amplitude(input_state, BasicState("|{1},{0}>")) == pytest.approx(-0.5)
    assert simulator.prob_amplitude(input_state, BasicState("|2,0>")) == pytest.approx(0)
    assert simulator.prob_amplitude(input_state, BasicState("|1,1>")) == pytest.approx(0)
    # prob_amplitude call is strict on annotations name
    assert simulator.prob_amplitude(input_state, BasicState("|{0}{2},0>")) == pytest.approx(0)

    input_state = StateVector(NoisyFockState("|{0},{1}>"))
    assert simulator.prob_amplitude(input_state, BasicState("|{0}{1},0>")) == pytest.approx(0.5j)
    assert simulator.prob_amplitude(input_state, BasicState("|0,{0}{1}>")) == pytest.approx(0.5j)
    assert simulator.prob_amplitude(input_state, BasicState("|{0},{1}>")) == pytest.approx(0.5)
    assert simulator.prob_amplitude(input_state, BasicState("|{1},{0}>")) == pytest.approx(-0.5)
    assert simulator.prob_amplitude(input_state, BasicState("|2,0>")) == pytest.approx(0)
    assert simulator.prob_amplitude(input_state, BasicState("|1,1>")) == pytest.approx(0)
    # prob_amplitude call is strict on annotations name
    assert simulator.prob_amplitude(input_state, BasicState("|{0}{2},0>")) == pytest.approx(0)

def test_simulator_probability():
    input_state = BasicState("|{0},{1}>")
    simulator = Simulator(SLOSBackend())
    simulator.set_circuit(BS())
    # Output annotations are ignored for a probability call
    assert simulator.probability(input_state, BasicState("|{0}{1},0>").clear_annotations()) == pytest.approx(0.25)
    assert simulator.probability(input_state, BasicState("|2,0>")) == pytest.approx(0.25)
    assert simulator.probability(input_state, BasicState("|0,2>")) == pytest.approx(0.25)
    assert simulator.probability(input_state, BasicState("|1,1>")) == pytest.approx(0.5)

    input_state = BasicState("|1,1>")
    assert simulator.probability(input_state, BasicState("|{0}{1},0>").clear_annotations()) == pytest.approx(0.5)
    assert simulator.probability(input_state, BasicState("|2,0>")) == pytest.approx(0.5)
    assert simulator.probability(input_state, BasicState("|0,2>")) == pytest.approx(0.5)
    assert simulator.probability(input_state, BasicState("|1,1>")) == pytest.approx(0.0)

    input_state = StateVector(NoisyFockState("|{0},{1}>"))
    assert simulator.probability(input_state, BasicState("|{0}{1},0>").clear_annotations()) == pytest.approx(0.25)
    assert simulator.probability(input_state, BasicState("|2,0>")) == pytest.approx(0.25)
    assert simulator.probability(input_state, BasicState("|0,2>")) == pytest.approx(0.25)
    assert simulator.probability(input_state, BasicState("|1,1>")) == pytest.approx(0.5)


def test_simulator_probs_sv():
    st1 = StateVector("|0,1>")
    st2 = StateVector("|1,0>")
    sv = st1 + st2
    simulator = Simulator(SLOSBackend())
    c = BS.H()
    simulator.set_circuit(c)
    result = simulator.probs(sv)
    assert len(result) == 1
    assert result[BasicState("|1,0>")] == pytest.approx(1)

    input_state = BasicState("|{0},{1}>") + BasicState([1, 1])
    simulator.set_circuit(c)
    result = simulator.probs(input_state)
    assert len(result) == 3
    assert result[BasicState("|2,0>")] == pytest.approx(3/8)
    assert result[BasicState("|0,2>")] == pytest.approx(3/8)
    assert result[BasicState("|1,1>")] == pytest.approx(1/4)

    simulator.set_circuit(BS())
    s_boson = StateVector(NoisyFockState("|{0},{1}>")) + StateVector(NoisyFockState("|{1},{0}>"))
    s_fermion = StateVector(NoisyFockState("|{0},{1}>")) - StateVector(NoisyFockState("|{1},{0}>"))
    result_boson = simulator.probs(s_boson)
    assert len(result_boson) == 2
    assert result_boson[BasicState("|2,0>")] == pytest.approx(1/2)
    assert result_boson[BasicState("|0,2>")] == pytest.approx(1/2)
    result_fermion = simulator.probs(s_fermion)
    assert len(result_fermion) == 1
    assert result_fermion[BasicState("|1,1>")] == pytest.approx(1)

    result2_2 = simulator.probs(BasicState("|2,2>"))
    assert len(result2_2) == 3
    assert result2_2[BasicState("|4,0>")] == pytest.approx(0.375)
    assert result2_2[BasicState("|2,2>")] == pytest.approx(0.25)
    assert result2_2[BasicState("|0,4>")] == pytest.approx(0.375)


def test_evolve_indistinguishable():
    simulator = Simulator(SLOSBackend())
    simulator.set_circuit(BS.H())
    sv1 = BasicState([1, 1])
    sv1_out = simulator.evolve(sv1)
    assert_sv_close(sv1_out, math.sqrt(2)/2*StateVector([2, 0]) - math.sqrt(2)/2*StateVector([0, 2]))
    sv1_out_out = simulator.evolve(sv1_out)
    assert_sv_close(sv1_out_out, StateVector([1, 1]))


def test_evolve_distinguishable():
    simulator = Simulator(SLOSBackend())
    simulator.set_circuit(BS.H())
    sv2 = StateVector(NoisyFockState("|{0},{0}{1}>"))
    sv2_out = simulator.evolve(sv2)
    assert pytest.approx(sv2_out[BasicState('|2{0}{1},0>')]) == 1/2
    assert pytest.approx(sv2_out[BasicState('|2{0},{1}>')]) == -1/2
    assert pytest.approx(sv2_out[BasicState('|{1},2{0}>')]) == -1/2
    assert pytest.approx(sv2_out[BasicState('|0,2{0}{1}>')]) == 1/2
    sv2_out_out = simulator.evolve(sv2_out)
    assert_sv_close(sv2_out_out, sv2)


def test_evolve_phase():
    input_state = StateVector([2, 0]) + StateVector([1, 1])
    c = Circuit(2).add(1, PS(phi=math.pi/3))
    simu = Simulator(SLOSBackend())
    simu.set_circuit(c)
    output_sv = simu.evolve(input_state)
    assert output_sv[BasicState([1, 1])] == pytest.approx(complex(math.sqrt(2)/4, math.sqrt(6)/4))

    input_state2 = StateVector([0, 0])
    assert simu.evolve(input_state2) == StateVector([0,0])


def test_simulator_evolve_svd():
    input_svd = SVDistribution({StateVector([1, 1]): 0.2,
                                StateVector([2, 0]): 0.8})
    b = SLOSBackend()
    b.set_circuit(Circuit(2).add(0, BS.H()))
    sim = Simulator(b)
    svd_expected = SVDistribution({(math.sqrt(2)/2)*BasicState([2,0])-(math.sqrt(2)/2)*BasicState([0,2]): 0.2,
                                   0.5*BasicState([2,0])+0.5*BasicState([0,2])+(math.sqrt(2)/2)*BasicState([1,1]): 0.8})

    assert_svd_close(sim.evolve_svd(input_svd)['results'], svd_expected)

    ps = PostSelect("[0] == 1")
    sv = BasicState([0, 1]) + BasicState([1, 0])
    sv.normalize()
    input_svd_2 = SVDistribution({sv: 0.2,
                                  StateVector([1,0]): 0.8})
    sim.set_postselection(ps)
    output_svd_2 = sim.evolve_svd(input_svd_2)["results"]
    assert len(output_svd_2) == 1
    assert output_svd_2[StateVector([1,0])] == pytest.approx(1)


def test_probs_svd_with_heralds():
    sim = Simulator(SLOSBackend())
    sim.set_circuit(Circuit(4) // BS() // (2, BS()))
    heralds = {1: 0, 3: 0}
    sim.set_selection(heralds=heralds)
    sim.compute_physical_logical_perf(True)
    results = sim.probs_svd(SVDistribution(BasicState([1]*4)))
    assert results["logical_perf"] == pytest.approx(0.5 ** 2)
    assert results["results"][BasicState([2, 0, 2, 0])] == 1

    sim.set_min_detected_photons_filter(4)
    results = sim.probs_svd(SVDistribution({
        BasicState([1, 0, 0, 0]): 0.4,
        BasicState([1, 1, 0, 0]): 0.3,
        BasicState([1, 1, 1, 0]): 0.2,
        BasicState([1, 1, 1, 1]): 0.1,
    }))
    assert results["physical_perf"] == pytest.approx(0.1)
    assert results["logical_perf"] == pytest.approx(0.5 ** 2)
    assert results["results"][BasicState([2, 0, 2, 0])] == 1

    sim.set_min_detected_photons_filter(0)
    results = sim.probs_svd(SVDistribution({
        BasicState([1, 0, 0, 0]) + BasicState([0, 0, 1, 0]): 0.4,
        BasicState([0, 2, 0, 0]) - BasicState([2, 0, 0, 0]): 0.6,  # The photons are outputted together
    }))
    assert results["physical_perf"] == pytest.approx(1)
    assert results["logical_perf"] == pytest.approx(0.5)
    assert results["results"][BasicState([2, 0, 0, 0])] == pytest.approx(.6)

    superposed_state = StateVector(NoisyFockState("|0,{0},{1},0>")) + StateVector(NoisyFockState("|0,{1},{0},0>"))
    in_svd = SVDistribution({superposed_state: 1})
    circuit = Circuit(4)
    circuit.add(1, BS.H()).add(0, BS.H(BS.r_to_theta(1 / 3), phi_tl=-math.pi / 2, phi_bl=math.pi, phi_tr=math.pi / 2))
    circuit.add(2, BS.H(BS.r_to_theta(1 / 3))).add(1, BS.H())
    sim = Simulator(SLOSBackend())
    sim.set_circuit(circuit)
    sim.set_selection(heralds={1: 0, 2: 0})
    sim.compute_physical_logical_perf(True)
    res = sim.probs_svd(in_svd)
    assert len(res['results']) == 2
    assert res['results'][BasicState("|2,0,0,0>")] == pytest.approx(.5)
    assert res['results'][BasicState("|0,0,0,2>")] == pytest.approx(.5)
    assert res['logical_perf'] == pytest.approx(4 / 9)
    assert res['physical_perf'] == pytest.approx(1)


def test_evolve_with_heralds():
    sim = Simulator(SLOSBackend())
    sim.set_circuit(catalog['heralded cnot'].build_circuit())
    heralds = {4: 1, 5: 1}
    sim.set_selection(heralds=heralds)

    input_state = StateVector("|0,1,0,1,1,1>") + StateVector("|0,1,1,0,1,1>")
    assert_sv_close(sim.evolve(input_state), input_state)
    sim.keep_heralds(False)
    assert_sv_close(sim.evolve(input_state), StateVector("|0,1,0,1>") + StateVector("|0,1,1,0>"))

    input_state = BasicState("|0,1,0,1,1,1>")
    sim.keep_heralds(True)
    assert_sv_close(sim.evolve(input_state), StateVector("|0,1,1,0,1,1>"))
    sim.keep_heralds(False)
    assert_sv_close(sim.evolve(input_state), StateVector("|0,1,1,0>"))

    brightness = .9
    s = Source(brightness)
    svd = s.generate_distribution(input_state)
    sim.keep_heralds(True)
    keep_heralds_output = sim.evolve_svd(svd)
    assert keep_heralds_output['results'].m == 6
    sim.keep_heralds(False)
    discard_heralds_output = sim.evolve_svd(svd)
    assert discard_heralds_output['results'].m == 4

    assert_svd_close(keep_heralds_output['results'], discard_heralds_output['results'] * StateVector([1, 1]))

    sim.set_min_detected_photons_filter(2)
    sim.compute_physical_logical_perf(True)
    result = sim.evolve_svd(svd)
    assert_svd_close(result["results"], SVDistribution(BasicState([0, 1, 1, 0])))
    assert result["physical_perf"] == pytest.approx(brightness ** 4)
    assert result["logical_perf"] == pytest.approx(2 / 27)


def test_evolve_change_heralds():
    sim = Simulator(SLOSBackend())
    sim.set_circuit(Circuit(2).add(0, BS()))
    heralds = {1: 0}
    sim.set_selection(heralds=heralds)

    res = sim.evolve_svd(SVDistribution(BasicState([1, 0])))
    assert len(next(iter(res["results"]))) == 1

    sim.set_selection(heralds={})
    res = sim.evolve_svd(SVDistribution(BasicState([1, 0])))
    assert len(next(iter(res["results"]))) == 2


def get_comparison_setup():
    s = Source(.9)
    svd = s.generate_distribution(BasicState([1, 1, 1, 1]))
    U = Matrix.random_unitary(4)
    circuit = Circuit(4).add(0, unitary_components.Unitary(U))
    sim = Simulator(SLOSBackend())
    sim.set_circuit(circuit)
    dm = DensityMatrix.from_svd(svd)
    return sim, dm, svd


def test_evolve_density_matrix():

    sim, dm, svd = get_comparison_setup()
    final_svd = sim.evolve_svd(svd)["results"]
    final_dm = sim.evolve_density_matrix(dm)
    comparing_dm = DensityMatrix.from_svd(final_svd)

    assert max((final_dm.mat-comparing_dm.mat).data) < 1e-10


@flaky(max_runs=3)
def test_probs_density_matrix():

    sim, dm, svd = get_comparison_setup()

    probs_1 = sim.probs_svd(svd)["results"]
    probs_2 = sim.probs_density_matrix(dm)["results"]

    for key, value in probs_1.items():
        assert probs_2[key] == pytest.approx(value, rel=1e-4)

    for key, value in probs_2.items():
        assert probs_1[key] == pytest.approx(value, rel=1e-4)


def get_selection_setup(simulator, keep_heralds):
    circuit = Circuit(3) // BS.H(theta=0.8) // (1, BS.Rx(theta=1.3, phi_tr=0.4)) // (0, BS.Ry(theta=2.1))
    simulator.set_circuit(circuit)
    simulator.compute_physical_logical_perf(True)
    simulator.keep_heralds(keep_heralds)

    # Superposition inside a mixed state, with different numbers of photons
    sv = StateVector([1, 1, 0]) + 0.5j * StateVector([1, 0, 1])
    svd = SVDistribution({sv: 0.5, StateVector([0, 2, 0]): 0.3, StateVector([0, 1, 0]): 0.2})
    return svd, DensityMatrix.from_svd(svd)


SELECTIONS = [
    ({0: 1}, "", 0),
    ({}, "[1,2]==1", 0),
    ({2: 0}, "[0]<2", 0),
    ({0: 1}, "", 1),
    ({0: 3}, "", 0),  # Can't be satisfied
]


@pytest.mark.parametrize("simulator", [Simulator(SLOSBackend()), ExqaliburSimulator(SLAPBackend())])
@pytest.mark.parametrize("keep_heralds", [True, False])
@pytest.mark.parametrize("heralds, postselect, min_photons", SELECTIONS)
def test_probs_density_matrix_with_selection(simulator, keep_heralds, heralds, postselect, min_photons):
    svd, dm = get_selection_setup(simulator, keep_heralds)
    simulator.set_selection(min_photons, PostSelect(postselect), heralds)

    expected = simulator.probs_svd(svd)
    result = simulator.probs_density_matrix(dm)

    assert set(result["results"].keys()) == set(expected["results"].keys())
    for state, prob in expected["results"].items():
        assert result["results"][state] == pytest.approx(prob)
    for perf in ("global_perf", "physical_perf", "logical_perf"):
        assert result[perf] == pytest.approx(expected[perf])


@pytest.mark.parametrize("simulator", [Simulator(SLOSBackend()), ExqaliburSimulator(SLAPBackend())])
@pytest.mark.parametrize("keep_heralds", [True, False])
@pytest.mark.parametrize("heralds, postselect", [selection[:2] for selection in SELECTIONS[:3]])
def test_evolve_density_matrix_with_selection(simulator, keep_heralds, heralds, postselect):
    svd, dm = get_selection_setup(simulator, keep_heralds)
    # evolve_svd filters on the number of photons, including the heralds, while evolve_density_matrix does not
    simulator.set_selection(-sum(heralds.values()), PostSelect(postselect), heralds)

    evolved_dm = simulator.evolve_density_matrix(dm)
    logical_perf = simulator.logical_perf
    expected = simulator.evolve_svd(svd)

    assert logical_perf == pytest.approx(expected["logical_perf"])
    assert evolved_dm.mat.trace() == pytest.approx(1)
    expected_dm = DensityMatrix.from_svd(expected["results"], index=evolved_dm.index)
    assert abs(evolved_dm.mat - expected_dm.mat).max() == pytest.approx(0, abs=1e-6)


def test_evolve_density_matrix_impossible_selection():
    sim = Simulator(SLOSBackend())
    _, dm = get_selection_setup(sim, True)
    sim.set_heralds({0: 3})

    assert sim.evolve_density_matrix(dm).mat.nnz == 0
    assert sim.logical_perf == 0
