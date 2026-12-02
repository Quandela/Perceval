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

from abc import abstractmethod
import numpy as np
from scipy.linalg import sqrtm

from perceval.utils import BasicState
from perceval.components import (PauliType, PauliEigenStateType, get_pauli_eigenvector_matrix,
    get_pauli_eigenvectors, Experiment)
from perceval.runtime import AComputer

from .abstract_process_tomography import AProcessTomography
from .tomography_utils import _state_to_dens_matrix, _matrix_to_vector, _get_fixed_basis_ops, _compute_probs, \
    _generate_pauli_prep_index, _generate_pauli_index, _index_num_to_basis
from ..abstract_algorithm import AAlgorithm
from ..processor_compatibility import ProcessorCompatibilityMeta


class TomographyMLE(AAlgorithm, metaclass=ProcessorCompatibilityMeta):
    """
    Maximum likelihood Estimation for Quantum Tomography with an
    Accelerated Projected Gradient descent algorithm which takes an input guess and
    uses measurements to reconstruct quantum maps - either state or process.

    :param computer: The computer to use to perform the tomography
    :param experiment: A perceval Experiment with gate (or operation) on which process tomography
        needs to be performed
    """
    def __init__(self, computer: AComputer, experiment: Experiment, **kwargs):

        # experiment is needed due to multiple inheritance problems
        super().__init__(computer=computer, experiment=experiment, **kwargs)
        self._nqubit, odd_modes = divmod(experiment.m, 2)
        self._experiment = experiment.copy()
        if odd_modes:
            raise ValueError(
                f"Input experiment has an odd mode count ({experiment.m}) and thus, is not a logical gate")

        self._gate_logical_perf = None

        # following parameters are for the reconstruction algorithm
        self.decelerate_factor = kwargs.get('decelerate_factor', 0.5)
        # param decelerate_factor: Decreases the learning rate for a slower descent with a value in range (0,1)
        self.init_learn_rate = kwargs.get('init_learn_rate', 1)
        # param init_learn_rate: initial learning rate
        self.max_iterations = kwargs.get('max_iterations', 500)
        # :param max_iterations: maximum number of iterations
        self.convergence_precision = kwargs.get('convergence_precision', 1e-10)
        # tolerance on the negative log-likelihood optimality gap

    _LOGICAL0 = BasicState([1, 0])
    _LOGICAL1 = BasicState([0, 1])

    @abstractmethod
    def _probabilities(self, quantum_map: np.ndarray) -> np.ndarray:
        """Apply the linear measurement map to a state or normalized Choi matrix."""

    @abstractmethod
    def _adjoint(self, weights: np.ndarray) -> np.ndarray:
        """Apply the adjoint measurement map to one real weight per outcome."""

    def _negative_log_likelihood(self, probabilities: np.ndarray) -> float:
        observed = self._data_function > 0
        p = probabilities[observed]
        if np.any(p <= 0):
            return np.inf
        return -np.dot(self._data_function[observed], np.log(p))

    def _log_likelihood_func(self, quantum_map: np.ndarray) -> float:
        return self._negative_log_likelihood(self._probabilities(quantum_map))

    def _grad_log_likelihood_func(self, quantum_map: np.ndarray) -> np.ndarray:
        # For p = A(rho), the negative log-likelihood gradient is -A*(f / p).
        p = self._probabilities(quantum_map)
        weights = np.divide(self._data_function, p, out=np.zeros_like(p), where=self._data_function > 0)
        return -self._adjoint(weights)

    @abstractmethod
    def _povm_data(self):
        pass

    def _collect_data(self, prep_state_indices, state_meas_indices) -> list:
        # performs measurements on the output_state for given preparation and measurement state indices at each qubit

        output_distribution, self._gate_logical_perf = _compute_probs(self, prep_state_indices, state_meas_indices,
                                                                      denormalize=False)

        measured_output = []
        for j in range(2**self._nqubit):
            measurement_state = BasicState()
            for m in range(self._nqubit - 1, -1, -1):
                if (j // (2 ** m)) % 2 == 0:
                    measurement_state *= self._LOGICAL0
                else:
                    measurement_state *= self._LOGICAL1

            measured_output.append(output_distribution[measurement_state] / (3 ** self._nqubit))
        return measured_output

    def _povm_state(self) -> list:
        # Gives a set of measurement states, so they form a set of informationally complete measurements.
        # For 1 qubit, they are (order important) : |0>,|1>,|+>,|->,|i+>,|i->,
        # These measurement states are eigenvectors of the tensor products of Pauli operators

        d = 2 ** self._nqubit
        povm_state = []

        basis = list(PauliEigenStateType)
        pauli_eigen_basis = []
        for pauli_eigenv in basis:
            pauli_eigen_basis.append(get_pauli_eigenvectors(pauli_eigenv))

        for pauli_index in range(3 ** self._nqubit):
            # iterates over pauli operators I(equivalent to Z),X,Y or their tensor products
            # pauli_list = []  # saves on each element the pauli index for this qubit
            #
            pauli_list = _index_num_to_basis(pauli_index, self._nqubit, 3)

            X = [np.array([1], dtype=np.cdouble)] * d  # neutral elements for tensor products

            for qubit_index in range(self._nqubit):
                for eigenvector_index in range(d):  # iterates over the eigenvectors of the pauli operator
                    eigenvector_list = _index_num_to_basis(eigenvector_index, self._nqubit, 2)
                    X[eigenvector_index] = np.kron(X[eigenvector_index],
                                                   pauli_eigen_basis[2 * pauli_list[qubit_index]
                                                                     + eigenvector_list[qubit_index]])
                    # X[] = Kroneckor_product (X[], pauli_eigen_basis[] + eigenvector[])
            povm_state += X
        return povm_state

    def _povm_operator(self) -> list:
        # Gives a POVM (positive operator value measure) set suited for tomography
        B = self._povm_state()
        povm_op = []
        for state in B:
            povm_op.append(_state_to_dens_matrix(state) / (3 ** self._nqubit))
        return povm_op

    def _input_basis(self) -> list:
        # Computes input density matrix basis (similar to POVM but not same order)

        input_basis = []
        for j in range(6 ** self._nqubit):
            k = _index_num_to_basis(j, self._nqubit, 6)

            M = 1
            v = 1
            for i in reversed(k):
                M = np.kron(get_pauli_eigenvector_matrix(PauliType(i // 2)), M)
                # Kronecker_product(pauli_eigen_vector[index],M)
                if i % 2 == 0:
                    v = np.kron([[1], [0]], v)
                else:
                    v = np.kron([[0], [1]], v)
            input_basis.append(_state_to_dens_matrix(np.dot(M, v)))
        return input_basis

    @staticmethod
    def _proj(h_matrix: np.ndarray) -> np.ndarray:
        # Euclidean projection of the eigenvalues onto the probability simplex (Appendix C.1).
        values, vectors = np.linalg.eigh(h_matrix)
        # The projection is translation invariant. Subtract the maximum before
        # finding the threshold so a large leading eigenvalue cannot swallow the unit trace.
        # Eigenvalues more than one below the maximum cannot enter the active set.
        values = np.maximum(values - values[-1], -1.0)
        descending = values[::-1]
        thresholds = (np.cumsum(descending) - 1) / np.arange(1, len(values) + 1)
        threshold = thresholds[descending > thresholds][-1]
        return (vectors * np.maximum(values - threshold, 0)) @ vectors.conj().T

    def _perform_mle_tomography(self, init_guess_quantum_map: np.ndarray) -> np.ndarray:
        # APG with adaptive restart, Shang, Zhang & Ng (2017), doi:10.1103/PhysRevA.95.062336.
        current = extrapolated = init_guess_quantum_map
        theta = 1
        step = self.init_learn_rate
        if not np.isfinite(step) or step <= 0 or not 0 < self.decelerate_factor < 1:
            raise ValueError("APG requires a finite positive learning rate and 0 < decelerate_factor < 1")

        observed = self._data_function > 0
        min_fraction = 0.01
        current_probs = self._probabilities(current)
        current_value = self._negative_log_likelihood(current_probs)
        for iteration in range(self.max_iterations):
            probs = self._probabilities(extrapolated)
            # Fraction-to-boundary safeguard: a roundoff-sized positive probability
            # for an observed outcome can make the next likelihood gradient enormous.
            if np.any(probs[observed] <= min_fraction * current_probs[observed]):
                extrapolated, theta = current, 1
                probs = current_probs
            value = self._negative_log_likelihood(probs)
            gradient = self._grad_log_likelihood_func(extrapolated)

            # Minimize the tangent plane over trace-one PSD matrices. Its minimum
            # is a lower bound on the optimum even when the extrapolate is not PSD.
            lower_bound = value - np.vdot(gradient, extrapolated).real + np.linalg.eigvalsh(gradient)[0]
            if current_value - lower_bound <= self.convergence_precision:
                return current

            last_step = step
            if iteration:
                step *= 1.1  # Try increasing the accepted step again (Appendix C.3).

            for _ in range(128):
                candidate = self._proj(extrapolated - step * gradient)
                delta = candidate - extrapolated
                candidate_probs = self._probabilities(candidate)
                candidate_value = self._negative_log_likelihood(candidate_probs)
                if (not np.isfinite(candidate_value)
                        or np.any(candidate_probs[observed] < min_fraction * probs[observed])):
                    step *= min(0.5, self.decelerate_factor)
                    continue

                # Check the quadratic upper bound, then use its curvature estimate
                # to reduce an over-large trial step (Shang et al., qse_apg.m).
                remainder = (candidate_value - value) - np.vdot(gradient, delta).real
                quadratic = 0.5 * np.vdot(delta, delta).real
                if remainder <= quadratic / step + np.spacing(abs(value)):
                    break
                step = min(step * self.decelerate_factor, quadratic / remainder)
            else:
                # The extrapolate need not be PSD. Retry from the last feasible iterate.
                if theta == 1:
                    raise RuntimeError("APG line search could not find a valid step")
                extrapolated, theta, step = current, 1, last_step
                continue

            movement = candidate - current
            if np.vdot(delta, movement).real < 0:
                extrapolated, theta = current, 1
                continue
            theta_hat = theta if theta == 1 else theta * np.sqrt(last_step / step)
            theta = (1 + np.hypot(1, 2 * theta_hat)) / 2
            extrapolated = candidate + ((theta_hat - 1) / theta) * movement
            current, current_probs, current_value = candidate, candidate_probs, candidate_value
        return current


class StateTomographyMLE(TomographyMLE):
    """
    Maximum likelihood estimations to reconstruct quantum state density matrices.

    :param computer: The computer to use to perform the tomography
    :param experiment: A perceval Experiment with gate (or operation) on which process tomography
        needs to be performed
    """
    def __init__(self, computer: AComputer, experiment: Experiment, **kwargs):
        super().__init__(computer, experiment, **kwargs)
        self._povm_ops = np.asarray(self._povm_operator())
        self._guess_density_matrix = np.eye(2 ** self._nqubit) / (2 ** self._nqubit)
        self._povm_data()  # to set self._data_function -> all the measured data

    def _povm_data(self):
        # Performing a POVM (positive operator value measure) on the quantum experiment
        # in the informationally complete Pauli basis, i.e. choosing all the eigenvectors of the Pauli operators.
        # They are |0>,|1>,|+>,|->,|i+>,|i->

        measurement_indices = _generate_pauli_index(self._nqubit)

        preparation_indices = [PauliEigenStateType.Zm]  * self._nqubit
        # Input Preparation fixed to |0> for state tomography

        data_function = []
        for val in measurement_indices:
            if PauliType.Z in val:
                continue
            data_function += self._collect_data(preparation_indices, state_meas_indices=val)
        self._data_function = np.asarray(data_function)

    def _probabilities(self, rho: np.ndarray) -> np.ndarray:
        return np.einsum('ij,kji->k', rho, self._povm_ops).real

    def _adjoint(self, weights: np.ndarray) -> np.ndarray:
        return np.einsum('k,kij->ij', weights, self._povm_ops)

    def state_tomography_density_matrix(self) -> np.ndarray:
        return self._perform_mle_tomography(self._guess_density_matrix)

    @staticmethod
    def state_fidelity(target_state_dm: np.ndarray, computed_state_dm: np.ndarray) -> float:
        """
        Computes the fidelity of the density matrix reconstructed after State Tomography using MLE algorithm
        :param target_state_dm: target Density Matrix of the State
        :param computed_state_dm: reconstructed Density Matrix of the State
        :return: fidelity of the reconstructed state
        """
        rx = sqrtm(target_state_dm)
        z = np.linalg.multi_dot([rx, computed_state_dm, rx])
        return np.real(np.trace(sqrtm(z)) ** 2)


class ProcessTomographyMLE(TomographyMLE, AProcessTomography):
    """
    Maximum likelihood estimations to reconstruct a given quantum process.

    :param computer: The computer to use to perform the tomography
    :param experiment: A perceval Experiment with gate (or operation) on which process tomography
        needs to be performed
    """
    def __init__(self, computer: AComputer, experiment: Experiment, **kwargs):
        TomographyMLE.__init__(self, computer, experiment, **kwargs)
        AProcessTomography.__init__(self, computer, experiment, **kwargs)

        self._povm_data()
        self._inputs = np.asarray(self._input_basis())
        self._povm_ops = np.asarray(self._povm_operator())
        dimension = 4 ** self._nqubit
        self._guess_choi_matrix = np.eye(dimension, dtype=np.cdouble) / dimension

    def _povm_data(self):
        # Performing a POVM (positive operator value measure) on the quantum experiment
        # in the informationally complete Pauli basis, i.e. choosing all the eigenvectors of the Pauli operators.
        # They are |0>,|1>,|+>,|->,|i+>,|i->

        # measurement is always on 3 Paulitype I, X, Y : Z is moved away
        # prep has 6 options -> 4 pauli and 2 other are some combo
        # of that itself -> find which and decide how to implement

        preparation_states = _generate_pauli_prep_index(self._nqubit)
        measurement_states = _generate_pauli_index(self._nqubit)

        data_function = []
        for value in preparation_states:
            f_per_prep = []
            for meas_indices in measurement_states:
                if PauliType.Z in meas_indices:
                    continue
                f_per_prep += self._collect_data(prep_state_indices=value, state_meas_indices=meas_indices)

            data_function.append(f_per_prep)
        self._data_function = np.asarray(data_function)

    def _probabilities(self, choi_matrix: np.ndarray) -> np.ndarray:
        # p_ml = d Tr[Choi (input_m.T ⊗ POVM_l)]. Contract the two factors separately.
        d = 2 ** self._nqubit
        return d * np.einsum('iajb,mij,lba->ml', choi_matrix.reshape(d, d, d, d),
                             self._inputs, self._povm_ops, optimize=True).real

    def _adjoint(self, weights: np.ndarray) -> np.ndarray:
        d = 2 ** self._nqubit
        gradient = np.einsum('ml,mji,lab->iajb', weights, self._inputs, self._povm_ops, optimize=True)
        return d * gradient.reshape(d * d, d * d)

    def chi_matrix(self) -> np.ndarray:
        """
        Computes the chi matrix of the quantum process under study using the MLE tomography
        :return: chi matrix
        """
        choi = self._perform_mle_tomography(self._guess_choi_matrix)
        X = np.zeros((len(choi), len(choi)), dtype=np.cdouble)

        for m in range(len(choi)):
            P_m = np.conjugate(np.transpose(_matrix_to_vector(np.transpose(_get_fixed_basis_ops(m, self._nqubit)))))

            for n in range(len(choi)):
                X[m, n] = (1 / 2 ** self._nqubit) * np.linalg.multi_dot(
                    [P_m, choi, _matrix_to_vector(np.transpose(_get_fixed_basis_ops(n, self._nqubit)))])
        return X
