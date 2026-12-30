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

import pytest
from perceval import Processor, Unitary, LC, Matrix, BSDistribution, BasicState, NoiseModel, Detector, SVDistribution, \
    PostSelect, post_select_distribution, BS, Circuit, DensityMatrix, StateVector
from perceval.algorithm import Sampler
from perceval.simulators.loss_simulator import LossSimulator
from perceval.simulators.simulator import Simulator
from perceval.backends._slos import SLOSBackend
from .._test_utils import assert_bsd_close, assert_svd_close

U = Matrix.random_unitary(2)
loss = .3
input_state = BasicState([1, 1])


def test_lc_minimal():
    components = [((0,), LC(loss))]
    expected_svd = BSDistribution()
    expected_svd[BasicState([0])] = loss ** 2
    expected_svd[BasicState([1])] = 2 * loss * (1 - loss)
    expected_svd[BasicState([2])] = (1 - loss) ** 2
    simu = LossSimulator(Simulator(SLOSBackend()))
    simu.set_circuit(components)
    simu.set_min_detected_photons_filter(0)
    res = simu.probs(BasicState([2]))
    assert_bsd_close(res, expected_svd)


def test_lc_detectors():
    components = [((0,), LC(loss))]
    expected_svd = BSDistribution()
    expected_svd[BasicState([0])] = loss ** 2
    expected_svd[BasicState([1])] = 1 - loss ** 2
    simu = LossSimulator(Simulator(SLOSBackend()))
    simu.set_circuit(components)
    simu.set_min_detected_photons_filter(0)

    detector = Detector.threshold()
    assert simu._prepare_detectors([detector]) == [detector, None]

    res = simu.probs_svd(SVDistribution(BasicState([2])), [detector])
    assert_bsd_close(res["results"], expected_svd)


def test_lc_commutative():
    # All LC on the input or on the output of the processor yield the same results
    components_1 = [((0, 1), Unitary(U)),
                    ((0,), LC(loss)),
                    ((1,), LC(loss))]

    components_2 = [((0,), LC(loss)),
                    ((1,), LC(loss)),
                    ((0, 1), Unitary(U))]

    simu = LossSimulator(Simulator(SLOSBackend()))
    simu.set_circuit(components_1)
    simu.set_min_detected_photons_filter(0)
    res_1 = simu.probs(input_state)
    simu.set_circuit(components_2)
    res_2 = simu.probs(input_state)
    assert_bsd_close(res_1, res_2)


def test_lc_source_losses_equivalence():
    # When the losses are balanced
    p = Processor("SLOS", Unitary(U), NoiseModel(transmittance=1 - loss))
    p.with_input(input_state)
    p.min_detected_photons_filter(0)

    components_1 = [((0, 1), Unitary(U)),
                    ((0,), LC(loss)),
                    ((1,), LC(loss))]
    simu = LossSimulator(Simulator(SLOSBackend()))
    simu.set_circuit(components_1)
    simu.set_min_detected_photons_filter(0)
    res_1 = simu.probs(input_state)

    sampler = Sampler(p)
    real_out = sampler.probs()["results"]
    assert_bsd_close(real_out, res_1)


def test_lc_perf():
    p = Processor("SLOS", 2)
    p.add(1, LC(loss))

    p.add_herald(1, 1)
    p.min_detected_photons_filter(1)
    p.compute_physical_logical_perf(True)

    p.with_input(BasicState([1]))

    res = p.probs()

    assert res["logical_perf"] == pytest.approx(1), "Wrong logical perf with LC and heralds"
    assert res["physical_perf"] == pytest.approx(1 - loss), "Wrong physical_perf with LC and heralds"


def test_logical_selection():
    backend = SLOSBackend()
    simulator = LossSimulator(Simulator(backend))

    input_state = BasicState([1, 0])

    input_circ = [((0, 1), Unitary(U)),
                    ((0,), LC(loss)),
                    ((1,), LC(loss / 2))]  # Break symmetry
    simulator.set_circuit(input_circ)
    non_filtered = simulator.probs(input_state)

    heralds = {}
    postselect = PostSelect('[1]>0')
    simulator.set_selection(postselect=postselect, heralds=heralds)

    res = simulator.probs_svd(SVDistribution(input_state))
    filtered, perf = res["results"], res["global_perf"]
    theo_filtered, theo_perf = post_select_distribution(non_filtered, postselect, heralds)

    assert_bsd_close(theo_filtered, filtered)
    assert theo_perf == pytest.approx(perf)

    heralds = {1: 0}
    postselect = PostSelect()
    simulator.set_selection(postselect=postselect, heralds=heralds)
    simulator.keep_heralds(False)

    res = simulator.probs_svd(SVDistribution(input_state))
    filtered, perf = res["results"], res["global_perf"]
    theo_filtered, theo_perf = post_select_distribution(non_filtered, postselect, heralds, False)

    assert_bsd_close(theo_filtered, filtered)
    assert theo_perf == pytest.approx(perf)

    heralds = {1: 0}
    postselect = PostSelect("[0]>0")
    simulator.set_selection(postselect=postselect, heralds=heralds)
    simulator.keep_heralds(True)

    res = simulator.probs_svd(SVDistribution(input_state))
    filtered, perf = res["results"], res["global_perf"]
    theo_filtered, theo_perf = post_select_distribution(non_filtered, postselect, heralds)

    assert_bsd_close(theo_filtered, filtered)
    assert theo_perf == pytest.approx(perf)


def get_lossy_simulator(keep_heralds=True, perf=False):
    simulator = LossSimulator(Simulator(SLOSBackend()))
    simulator.set_circuit([((0, 1), BS.H(theta=0.8)),
                           ((0,), LC(0.3)),
                           ((1, 2), BS.Rx(theta=1.3, phi_tr=0.4)),
                           ((1,), LC(0.6)),
                           ((0, 1), BS.Ry(theta=2.1))])
    simulator.keep_heralds(keep_heralds)
    simulator.compute_physical_logical_perf(perf)
    return simulator


def test_evolve_svd_single_photon():
    simulator = LossSimulator(Simulator(SLOSBackend()))
    simulator.set_circuit([((0, 1), BS.H()), ((0,), LC(loss)), ((1,), LC(loss))])

    res = simulator.evolve_svd(BasicState([1, 0]))

    # The vacuum is not superposed with the state in which the photon is not lost
    expected = SVDistribution({StateVector([1, 0]) + StateVector([0, 1]): 1 - loss, StateVector([0, 0]): loss})
    assert_svd_close(res["results"], expected)
    assert res["global_perf"] == pytest.approx(1)


def test_evolve_svd_density_matrix():
    # Compare with the density matrix formalism
    input_sv = StateVector([1, 1, 0]) + 0.5j * StateVector([1, 0, 1])
    input_svd = SVDistribution({input_sv: 0.6, StateVector([0, 2, 0]): 0.4})
    res = get_lossy_simulator().evolve_svd(input_svd)["results"]

    dm = DensityMatrix.from_svd(input_svd)
    simulator = Simulator(SLOSBackend())
    for circuit, lossy_mode, prob in [(Circuit(3) // BS.H(theta=0.8), 0, 0.3),
                                      (Circuit(3) // (1, BS.Rx(theta=1.3, phi_tr=0.4)), 1, 0.6),
                                      (Circuit(3) // BS.Ry(theta=2.1), None, None)]:
        simulator.set_circuit(circuit)
        dm = simulator.evolve_density_matrix(dm)
        if lossy_mode is not None:
            dm.apply_loss(lossy_mode, prob)

    difference = DensityMatrix.from_svd(res, index=dm.index).mat - dm.mat
    assert abs(difference).max() == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("perf", [True, False])
@pytest.mark.parametrize("keep_heralds", [True, False])
@pytest.mark.parametrize("heralds, postselect, min_photons", [
    ({}, "", 0), ({}, "", 2), ({0: 1}, "", 0), ({0: 1}, "", 1), ({2: 0}, "[1]>0", 1)])
def test_evolve_svd_selection(perf, keep_heralds, heralds, postselect, min_photons):
    simulator = get_lossy_simulator(keep_heralds, perf)
    simulator.set_selection(min_photons, PostSelect(postselect), heralds)
    svd = SVDistribution({StateVector([1, 1, 0]): 0.6, StateVector([0, 1, 1]): 0.4})

    res = simulator.evolve_svd(svd)
    expected = simulator.probs_svd(svd)

    assert res.keys() == expected.keys()
    for key in expected.keys() - {"results"}:
        assert res[key] == pytest.approx(expected[key])

    probs = BSDistribution()
    for sv, prob in res["results"].items():
        for state, amplitude in sv:
            probs[state] += prob * abs(amplitude) ** 2
    assert_bsd_close(probs, expected["results"])


def test_evolve_svd_impossible_selection():
    simulator = get_lossy_simulator(perf=True)
    simulator.set_heralds({0: 3})

    res = simulator.evolve_svd(BasicState([1, 1, 0]))

    assert len(res["results"]) == 0
    assert res["global_perf"] == 0


@pytest.mark.parametrize("previous_postselect", ["[0]==1", "[0]==0"])
def test_probs_svd_does_not_depend_on_previous_simulation(previous_postselect):
    svd = SVDistribution(BasicState([1, 1, 0]))
    simulator = get_lossy_simulator(perf=True)
    simulator.set_selection(1, PostSelect("[0]==1"), {})
    expected = simulator.probs_svd(svd)

    simulator = get_lossy_simulator(perf=True)
    simulator.set_selection(1, PostSelect(previous_postselect), {})
    simulator.probs(BasicState([1, 1, 0]))
    simulator.set_selection(1, PostSelect("[0]==1"), {})
    res = simulator.probs_svd(svd)

    assert_bsd_close(res["results"], expected["results"])
    for perf in ("global_perf", "physical_perf", "logical_perf"):
        assert res[perf] == pytest.approx(expected[perf])
