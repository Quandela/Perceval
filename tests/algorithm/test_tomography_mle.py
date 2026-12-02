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
import numpy as np

from perceval import SimulatedComputer, Experiment, NoiseModel
from perceval.components import catalog, BS, PauliEigenStateType
from perceval.algorithm import ProcessTomographyMLE, StateTomographyMLE, StateTomography
from perceval.algorithm.tomography.tomography_mle import TomographyMLE
from perceval.algorithm.tomography.tomography_utils import process_fidelity, is_physical
from perceval.runtime import Processor


CNOT_TARGET = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.cdouble)

GHZ_TARGET = np.zeros((8, 8))
GHZ_TARGET[0, 0], GHZ_TARGET[0, -1], GHZ_TARGET[-1, 0], GHZ_TARGET[-1, -1] = 1, 1, 1, 1
GHZ_TARGET /= 2

def fidelity_op_mle_process_tomography(experiment):
    # create mle process tomography object
    qpt_mle = ProcessTomographyMLE(SimulatedComputer("SLOS"), experiment)
    chi_op = qpt_mle.chi_matrix()

    chi_op_ideal = qpt_mle.chi_target(CNOT_TARGET)

    op_fidelity = process_fidelity(chi_op, chi_op_ideal)
    return op_fidelity


@pytest.mark.long_test
def test_fidelity_heralded_cnot():
    cnot_p = catalog["heralded cnot"].build_experiment()
    cnot_fidelity_mle = fidelity_op_mle_process_tomography(cnot_p)

    assert cnot_fidelity_mle == pytest.approx(1)

@pytest.mark.long_test
def test_ghz_state_tomography_mle():
    h_cnot_circ = catalog["klm cnot"].build_experiment()

    ghz_state_proc = Experiment(6)
    ghz_state_proc.add(0, BS.H())
    ghz_state_proc.add(0, h_cnot_circ)
    ghz_state_proc.add(2, h_cnot_circ)

    s_mle = StateTomographyMLE(SimulatedComputer("SLOS"), ghz_state_proc)

    ghz_state = s_mle.state_tomography_density_matrix()

    fidelity = s_mle.state_fidelity(GHZ_TARGET, ghz_state)

    assert np.trace(ghz_state) == pytest.approx(1)
    assert fidelity == pytest.approx(1)

@pytest.mark.long_test
def test_chi_cnot_from_mle_is_physical():
    cnot_p = catalog["klm cnot"].build_experiment()

    qpt = ProcessTomographyMLE(SimulatedComputer("SLOS"), cnot_p)

    chi_op = qpt.chi_matrix()
    res = is_physical(chi_op, nqubit=2)

    assert res['Trace=1'] is True  # if Chi has Trace = 1
    assert res['Hermitian'] is True  # if Chi is Hermitian
    assert res['Completely Positive'] is True  # if input Chi is Completely Positive


def test_one_qubit_process_gradient():
    process = ProcessTomographyMLE(SimulatedComputer("SLOS"), Experiment(BS.Ry(0.7)))
    choi = np.eye(4) / 4
    direction = np.diag([1., -1., -1., 1.])
    h = 1e-6
    derivative = (process._log_likelihood_func(choi + h * direction)
                  - process._log_likelihood_func(choi - h * direction)) / (2 * h)
    assert np.vdot(process._grad_log_likelihood_func(choi), direction).real == pytest.approx(derivative)


def test_one_qubit_process_reconstruction():
    gate = BS.H()
    process = ProcessTomographyMLE(SimulatedComputer("SLOS"), Experiment(gate))
    assert np.trace(process._guess_choi_matrix) == pytest.approx(1)
    ideal = process.chi_target(np.asarray(gate.compute_unitary()))
    assert process_fidelity(process.chi_matrix(), ideal) == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("indistinguishability, rate", [(0.7, 0.05), (0.7, 1), (0.9998, 1), (0.99995, 1)])
def test_noisy_bell_reconstruction(indistinguishability, rate, monkeypatch):
    # Fail promptly if backtracking ever starts retrying a stale condition again.
    project = TomographyMLE._proj
    remaining_projections = iter(range(8192))

    def bounded_projection(matrix):
        assert next(remaining_projections, None) is not None, "backtracking did not terminate"
        return project(matrix)

    monkeypatch.setattr(TomographyMLE, "_proj", staticmethod(bounded_projection))
    experiment = Experiment(4, noise=NoiseModel(indistinguishability=indistinguishability))
    experiment.add(0, BS.H())
    experiment.add(0, catalog["postprocessed cnot"].build_experiment())
    computer = SimulatedComputer("SLOS")
    linear = StateTomography(computer, experiment).perform_state_tomography([PauliEigenStateType.Zm] * 2)
    linear /= np.trace(linear)
    rho = StateTomographyMLE(computer, experiment, init_learn_rate=rate).state_tomography_density_matrix()
    assert np.trace(rho) == pytest.approx(1, abs=1e-10)
    np.testing.assert_allclose(rho, rho.conj().T, atol=1e-10, rtol=0)
    assert np.linalg.eigvalsh(rho).min() >= -1e-10
    np.testing.assert_allclose(rho, linear, atol=2e-4, rtol=0)


def test_project_spectrum_with_large_offset():
    # Adding a multiple of the identity preserves the nearest trace-one matrix.
    matrix = np.diag([1e20, 1e20, 0.])
    np.testing.assert_allclose(TomographyMLE._proj(matrix), np.diag([0.5, 0.5, 0.]))


def test_state_likelihood_at_zero_probability():
    tomography = StateTomographyMLE(SimulatedComputer("SLOS"), Experiment(2))
    # A zero count contributes zero. An observed but impossible outcome has infinite loss.
    assert np.isfinite(tomography._log_likelihood_func(np.diag([1., 0.])))
    assert tomography._log_likelihood_func(np.diag([0., 1.])) == np.inf
