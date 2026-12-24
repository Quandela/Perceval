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
import sys
from collections import defaultdict
from math import sqrt
from typing import Any

from exqalibur import SimpleSourceIterator
from multipledispatch import dispatch
from numbers import Number
from scipy.sparse import csc_array
import exqalibur as xq

from perceval.backends import AStrongSimulationBackend, ExqaliburBackendWrapper
from perceval.components import ACircuit, IDetector, get_detection_type, DetectionType, check_heralds_detectors, Source
from perceval.utils import BasicState, FockState, NoisyFockState, BSDistribution, StateVector, SVDistribution, PostSelect, global_params, \
    DensityMatrix, post_select_distribution, post_select_statevector, partial_progress_callable, ProgressCallback
from perceval.utils.density_matrix import FockBasis
from perceval.utils.density_matrix_utils import extract_upper_triangle
from perceval.utils.logging import get_logger
from perceval.runtime import cancel_requested
from perceval.serialization import serialize_binary

from ._simulator_utils import _to_bsd, _inject_annotation, _merge_sv, _annot_state_mapping, _split_by_photon_and_tag_count, \
    _list_merge, _separate_state
from ._simulate_detectors import simulate_detectors
from .simulator_interface import ISimulator


class Simulator(ISimulator):
    """
    A simulator class relying on a probability amplitude capable backend to simulate the output of a unitary
    non-polarized circuit given an BasicState, StateVector or SVDistribution input. The simulator is able to evolve
    or simulate the sampling a states with annotated photons.

    :param backend: A probability amplitude capable backend object
    """
    detector_cb_start = 0.9

    def __init__(self, backend: AStrongSimulationBackend):
        super().__init__()
        self._can_use_mask = False
        self._backend = backend
        self._invalidate_cache()
        self._logical_perf: float = 1
        self._rel_precision: float = 1e-6  # Precision relative to the highest probability of interest in probs_svd
        self._keep_heralds = True
        self._n_heralds = 0
        self._no_mask_heralded_modes = []

    @property
    def precision(self):
        return self._rel_precision

    @precision.setter
    def precision(self, value: float):
        assert isinstance(value, Number) and value >= 0., "Precision must be a positive number"
        self._rel_precision = value

    def set_precision(self, precision: float):
        """
        Set the precision of the simulator.
        When using probs_svd, states having a probability inferior to the precision times the highest probability
        will be discarded.
        """
        self.precision = precision

    def set_heralds(self, heralds):
        """
        Set the output heralds of the simulator. Any output that does not match the heralds will be discarded.
        Only used in probs, probs_svd, evolve, evolve_svd
        """
        self._invalidate_cache()
        self._n_heralds = sum(heralds.values())
        super().set_heralds(heralds)

    def keep_heralds(self, value: bool):
        """
        Tells the simulator to keep or discard ancillary modes in output states

        :param value: True to keep ancillaries/heralded modes, False to discard them (default is keep).
        """
        self._keep_heralds = value

    @property
    def logical_perf(self):
        return self._logical_perf

    def set_postselection(self, postselect: PostSelect | str):
        """Set a post-selection function

        :param postselect: a PostSelect object or a string describing it
        """
        if isinstance(postselect, str):
            postselect = PostSelect(postselect)

        if not isinstance(postselect, PostSelect):
            raise TypeError("param must be a PostSelect object")

        self._postselect = postselect

    def clear_postselection(self):
        """Clear the post-selection function"""
        self._postselect = PostSelect()

    def clear_heralds(self):
        self._invalidate_cache()
        self._heralds = {}
        self._n_heralds = 0

    def set_circuit(self, circuit: ACircuit, m = None):
        """Set a circuit for simulation.

        :param circuit: a unitary circuit without polarized components
        :param m: The number of modes in the circuit. Only used in LC and TD simulators.
         If not provided, it is inferred from the modes of the components of the circuit list.
        """
        self._invalidate_cache()
        self._backend.set_circuit(circuit)

    @dispatch(FockState, FockState)
    def prob_amplitude(self, input_state: FockState, output_state: FockState) -> complex:
        """Compute the probability amplitude of an output fock state versus an input fock state.

        :param input_state: A fock state
        :param output_state: A fock state

        :return: The complex probability amplitude
        """
        if input_state.n == 0:
            return complex(1) if output_state.n == 0 else complex(0)
        self._backend.set_input_state(input_state)
        return self._backend.prob_amplitude(output_state)

    @dispatch(NoisyFockState, NoisyFockState)
    def prob_amplitude(self, input_state: NoisyFockState, output_state: NoisyFockState) -> complex:
        """Compute the probability amplitude of an output fock state versus an input fock state.

        :param input_state: A noisy fock state
        :param output_state: A noisy fock state.

            >>> simulator.set_circuit(Circuit(1))  # One mode identity
            >>> simulator.prob_amplitude(NoisyFockState('|{0}>'), NoisyFockState('|{1}>'))
            0
            >>> simulator.prob_amplitude(NoisyFockState('|{0}>'), NoisyFockState('|{0}>'))
            1

        :return: The complex probability amplitude
        """
        if input_state.n == 0:
            return complex(1) if output_state.n == 0 else complex(0)
        input_map = _annot_state_mapping(input_state)
        output_map = _annot_state_mapping(output_state)
        if len(input_map) != len(output_map):
            return complex(0)
        probampli = 1
        for annot, in_s in input_map.items():
            if annot not in output_map:
                return complex(0)
            self._backend.set_input_state(in_s)
            probampli *= self._backend.prob_amplitude(output_map[annot])
        return probampli

    @dispatch(NoisyFockState, FockState)
    def prob_amplitude(self, input_state: NoisyFockState, output_state: FockState) -> complex:
        """Compute the probability amplitude of an output fock state versus an input fock state.

        :param input_state: A fock state with or without photon annotations
        :param output_state: A fock state with or without photon annotations. If the input state holds annotations,
            the output state must hold the same ones, otherwise the computed probability amplitude is 0.
        :return: The complex probability amplitude
        """
        return complex(0)

    @dispatch(FockState, NoisyFockState)
    def prob_amplitude(self, input_state: FockState, output_state: NoisyFockState) -> complex:
        """Compute the probability amplitude of an output fock state versus an input fock state.

        :param input_state: A fock state with or without photon annotations
        :param output_state: A fock state with or without photon annotations. If the input state holds annotations,
            the output state must hold the same ones, otherwise the computed probability amplitude is 0.
        :return: The complex probability amplitude
        """
        return complex(0)

    @dispatch(StateVector, FockState)
    def prob_amplitude(self, input_state: StateVector, output_state: FockState) -> complex:
        result = complex(0)
        for state, pa in input_state:
            result += self.prob_amplitude(state, output_state) * pa
        return result

    @dispatch(StateVector, NoisyFockState)
    def prob_amplitude(self, input_state: StateVector, output_state: NoisyFockState) -> complex:
        result = complex(0)
        for state, pa in input_state:
            result += self.prob_amplitude(state, output_state) * pa
        return result

    @dispatch(FockState, FockState)
    def probability(self, input_state: FockState, output_state: FockState) -> float:
        """Compute the probability of an output fock state versus an input fock state, simulating a measure.
        This call does not take heralding, post-selection or detector types into account

        :param input_state: A fock state with or without photon annotations
        :param output_state: A fock state, annotations are ignored
        :return: The probability (float between 0 and 1)
        """
        if input_state.n == 0:
            return 1 if output_state.n == 0 else 0
        input_list = [input_state]
        result = 0
        for p_output_state in output_state.partition(
                [input_state.n for input_state in input_list]):
            prob = 1
            for i_state, o_state in zip(input_list, p_output_state):
                self._backend.set_input_state(i_state)
                prob *= self._backend.probability(o_state)
            result += prob
        return result

    @dispatch(NoisyFockState, FockState)
    def probability(self, input_state: NoisyFockState, output_state: FockState) -> float:
        """Compute the probability of an output fock state versus an input fock state, simulating a measure.
        This call does not take heralding, post-selection or detector types into account

        :param input_state: A fock state with or without photon annotations
        :param output_state: A fock state, annotations are ignored
        :return: The probability (float between 0 and 1)
        """
        if input_state.n == 0:
            return 1 if output_state.n == 0 else 0
        input_list = input_state.separate_state()
        result = 0
        for p_output_state in output_state.partition(
                [input_state.n for input_state in input_list]):
            prob = 1
            for i_state, o_state in zip(input_list, p_output_state):
                self._backend.set_input_state(i_state)
                prob *= self._backend.probability(o_state)
            result += prob
        return result

    @dispatch(StateVector, FockState)
    def probability(self, input_state: StateVector, output_state: FockState) -> float:
        sv_out = self.evolve(input_state)  # This is not as optimized as it could be
        result = 0
        for state, pa in sv_out:
            if isinstance(state, NoisyFockState):
                state = state.clear_annotations()
            if state == output_state:
                result += abs(pa) ** 2
        return result

    @dispatch(StateVector, NoisyFockState)
    def probability(self, input_state: StateVector, output_state: NoisyFockState) -> float:
        output_state = output_state.clear_annotations()
        sv_out = self.evolve(input_state)  # This is not as optimized as it could be
        result = 0
        for state, pa in sv_out:
            if isinstance(state, NoisyFockState):
                state = state.clear_annotations()
            if state == output_state:
                result += abs(pa) ** 2
        return result

    def _invalidate_cache(self):
        self._evolve: dict[BasicState | tuple[BasicState, int], StateVector] = {}
        self.DEBUG_evolve_count = 0
        self.DEBUG_merge_count = 0

    def _evolve_cache(self, input_list: set[FockState]):
        for state in input_list:
            if state not in self._evolve:
                self._backend.set_input_state(state)
                self._evolve[state] = self._backend.evolve()
                self.DEBUG_evolve_count += 1

    def _evolve_cache_with_n(self, input_list: set[tuple[FockState, int]], non_pnr_detector_modes: list[int] | None = None):
        previous_n = None
        for state, n in sorted(input_list, key=lambda x: x[1]):
            if (state, n) not in self._evolve:
                if n != previous_n and n != 0:
                    previous_n = n
                    # The backend init the mask when setting the state and when setting the mask if there is an input state,
                    # no need to do it twice
                    self._backend._input_state = None
                    self.use_mask(n, non_pnr_detector_modes)

                self._backend.set_input_state(state)
                self._evolve[(state, n)] = self._backend.evolve()
                self.DEBUG_evolve_count += 1

    def _merge_probability_dist(self, input_list: list[FockState]) -> BSDistribution:
        distributions = [_to_bsd(self._evolve[input_state]) for input_state in input_list]
        self.DEBUG_merge_count += len(distributions) - 1
        return BSDistribution.list_tensor_product(distributions, merge_modes=True)

    @dispatch(FockState)
    def probs(self, input_state: FockState) -> BSDistribution:
        """
        Compute the probability distribution from a state input
        :param input_state: The input fock state or state vector
        :return: The post-selected output state distribution (BSDistribution)
        """
        input_list = [input_state]
        self._evolve_cache(set(input_list))
        result = self._merge_probability_dist(input_list)
        result, self._logical_perf = post_select_distribution(result, self._postselect, self._heralds, self._keep_heralds)
        return result

    @dispatch(NoisyFockState)
    def probs(self, input_state: NoisyFockState) -> BSDistribution:
        """
        Compute the probability distribution from a state input
        :param input_state: The input fock state or state vector
        :return: The post-selected output state distribution (BSDistribution)
        """
        input_list = input_state.separate_state()
        self._evolve_cache(set(input_list))
        result = self._merge_probability_dist(input_list)
        result, self._logical_perf = post_select_distribution(result, self._postselect, self._heralds, self._keep_heralds)
        return result

    @dispatch(StateVector)
    def probs(self, input_state: StateVector) -> BSDistribution:
        if len(input_state) == 1:
            return self.probs(input_state[0])
        return _to_bsd(self.evolve(input_state))

    def _probs_svd_generic(self, input_dist, p_threshold, non_pnr_detector_modes: list[int] | None,
                        progress_callback: ProgressCallback = None):
        """decomposed input:
        From a SVD = {
            pa_11*bs_11 + ... + pa_n1*bs_n1: p1,
            pa_12*bs_12 + ... + pa_n2*bs_n2: p2,
            ...
            pa_1k*bs_1k + ... + pa_nk*bs_nk: pk
        }
        the following data structure is built:
        [
            (p1, [
                    (pa_11, {annot_11*: bs_11*,..}),
                    ...
                    (pa_n1, {annot_n1*: bs_n1*,..})
                 ]
            ),
            ...
            (pk, [
                    (pa_1k, {annot_1k*: bs_1k*,..}),
                    ...
                    (pa_nk, {annot_nk*: bs_nk*,..})
                 ]
            )
        ]
        where {annot_xy*: bs_xy*,..} is a mapping between an annotation and a pure basic state"""
        decomposed_input = [(prob, [(pa, _annot_state_mapping(st)) for st, pa in sv], next(iter(sv.n)))
                            for sv, prob in input_dist.items()]  # sv.n has only one element

        # If sv.n >= state.n + n_heralds, we get all the Fock space in the result
        input_set = set([(state, self._best_n(s[2], state.n)) for s in decomposed_input for t in s[1] for state in t[1].values()])
        self._evolve_cache_with_n(input_set, non_pnr_detector_modes)

        """Reconstruct output probability distribution"""
        res = BSDistribution()
        for idx, (prob0, sv_data, n) in enumerate(decomposed_input):
            """First, recombine evolved state vectors given a single input"""
            result_sv = StateVector()
            for probampli, instate_list in sv_data:
                prob_sv = abs(probampli) ** 2
                evolved_in_s = StateVector()
                for annot, in_s in instate_list.items():
                    cached_res = _inject_annotation(self._evolve[(in_s, self._best_n(n, in_s.n))], annot)
                    evolved_in_s = _merge_sv(evolved_in_s, cached_res,
                                             prob_threshold=p_threshold / (10 * prob_sv * prob0))
                    if len(evolved_in_s) == 0:
                        break
                    self.DEBUG_merge_count += 1
                if evolved_in_s:
                    result_sv += probampli * evolved_in_s

            """Then, add the resulting distribution for a single input to the global distribution"""
            for bs, p in _to_bsd(result_sv).items():
                prob = p * prob0
                res[bs] += prob
                self._logical_perf += prob

            if progress_callback:
                exec_request = progress_callback((idx + 1) / len(decomposed_input), 'probs')
                if cancel_requested(exec_request):
                    raise RuntimeError("Cancel requested")

        if len(res):
            res.normalize()
        return res

    def _probs_svd_fast(self, input_dist, p_threshold, non_pnr_detector_modes: list[int] | None,
                        progress_callback: ProgressCallback = None):
        """decomposed input:
           From a SVD = {
               bs_1: p1,
               bs_2: p2,
               ...
               bs_k: pk
           }
           the following data structure is built:
           [
               (p1, [bs_1,]),
               ...
               (pk, [bs_k,])
           ]
           where [bs_x,] is the list of the un-annotated separated basic state (result of bs_x.separate_state())
        """
        if isinstance(input_dist, SVDistribution):
            decomposed_input = [(prob, _separate_state(sv[0]), sv[0].n) for sv, prob in input_dist.items()]
        else:
            decomposed_input = [(prob, states, sum(state.n for state in states)) for states, prob in input_dist]

        if len(decomposed_input) == 1 and len(decomposed_input[0][1]) == 1:
            # Shortcut: avoid recombination
            state = decomposed_input[0][1][0]
            n = decomposed_input[0][2]
            n = self._best_n(n, n)
            self.use_mask(n, non_pnr_detector_modes)
            self._backend.set_input_state(state)
            res = self._backend.prob_distribution()
            self._logical_perf += sum(res.values()) * decomposed_input[0][0]
            if len(res):
                res.normalize()
            return res

        """Create a cache with strong simulation of all unique input"""
        cache = {}

        input_dict = defaultdict(float)
        for (prob, states, n) in decomposed_input:
            for state in states:
                s = (state, self._best_n(n, state.n))
                current_prob = input_dict[s]
                if prob > current_prob:
                    input_dict[s] = prob

        len_input_set = len(input_dict)

        prog_cb = partial_progress_callable(progress_callback, max_val=0.5)  # From 0. to 0.5
        previous_n = None
        for idx,((state, n), prob0) in enumerate(sorted(input_dict.items(), key=lambda x: x[0][1])):
            if n != previous_n and n != 0:
                previous_n = n
                # The backend init the mask when setting the state and when setting the mask if there is an input state,
                # no need to do it twice
                self._backend._input_state = None
                self.use_mask(n, non_pnr_detector_modes)

            self._backend.set_input_state(state)
            cache[(state, n)] = self._backend.prob_iterator(p_threshold / (10 * prob0))
            if prog_cb and idx % 10 == 0:
                progress = (idx + 1) / len_input_set
                exec_request = prog_cb(progress, 'compute probability distributions')
                if cancel_requested(exec_request):
                    raise RuntimeError("Cancel requested")

        """Reconstruct output probability distribution"""
        res = BSDistribution()
        prog_cb = partial_progress_callable(progress_callback, min_val=0.5)  # From 0.5 to 1
        for idx, (prob0, bs_data, n) in enumerate(decomposed_input):
            """First, recombine evolved state vectors given a single input"""
            probs_in_s = _list_merge([cache[(state, self._best_n(n, state.n))] for state in bs_data],
                                     prob_threshold=p_threshold / (10 * prob0))
            self.DEBUG_merge_count += len(bs_data) - 1

            """
            1st step of computing logical performance:
            When using a mask, the sum of output probs sum(probs_in_s.values()) can be < 1.
            In this case add the success rate (the sum), weighted by the probability (prob0) of the input state to appear
            in the mixed state (input_dist, reworked to decomposed_input).
            """
            self._logical_perf += sum(probs_in_s.values()) * prob0

            """Then, add the resulting distribution to the global distribution"""
            for bs, p in probs_in_s.items():
                res[bs] += p * prob0

            if prog_cb and idx % 20 == 0:
                progress = (idx + 1) / len(decomposed_input)
                exec_request = prog_cb(progress, 'recombine distributions')
                if cancel_requested(exec_request):
                    raise RuntimeError("Cancel requested")

        """
        2nd step of computing logical performance:
        After the whole mixed state (input_dist) has been simulated,
        the `_logical_perf` is the probability of getting a state that is both physically and logically accepted.
        To get the probability of getting a state that is logically accepted knowing that it was physically accepted,
        we need to divide the current logical perf value by the physical perf
        """
        if len(res):
            res.normalize()
        return res

    def _get_prob_threshold(self, max_p: float) -> float:
        return max(global_params['min_p'], max_p * self._rel_precision)

    def _preprocess_iterator(self, svd: tuple[Source, FockState]) -> tuple[SimpleSourceIterator, float, float]:
        iterator = svd[0].create_iterator(svd[1], self.min_detected_photons_filter)
        iterator.prob_threshold = self._get_prob_threshold(iterator.max_p)

        return iterator, iterator.prob_threshold, iterator.physical_perf

    def _preprocess_svd(self, svd: SVDistribution) -> tuple[SVDistribution, float, bool, float]:
        """Trim input SVD given _rel_precision threshold and extract characteristics from it"""
        max_p = 0
        to_remove = set()  # O(1) to test __contains__ against O(n) for a list
        phys_perf = 1
        # We need to work on a copy. Let's do a first trim as copy
        for sv, p in svd.items():
            if max(sv.n) >= self.min_detected_photons_filter:
                max_p = max(p, max_p)
            else:
                phys_perf -= p
                to_remove.add(sv)
        p_threshold = self._get_prob_threshold(max_p)
        if len(to_remove):
            trimmed_svd = SVDistribution({state: pr for state, pr in svd.items() if pr > p_threshold and state not in to_remove})
        else:
            # Avoids hashing all states to test __contains__
            trimmed_svd = SVDistribution({state: pr for state, pr in svd.items() if pr > p_threshold})

        # At this stage, all states have at least one BS with enough photons
        to_remove = set()
        to_add = SVDistribution()
        for sv, p in trimmed_svd.items():
            if len(sv) != 1 and len(sv.n) != 1:
                new_svd = _split_by_photon_and_tag_count(sv)
                to_remove.add(sv)
                for split_sv, ps in new_svd.items():
                    prob = p * ps
                    # split_sv.n is a set so we can't use [0]
                    if max(split_sv.n) >= self.min_detected_photons_filter:
                        to_add[split_sv] += prob
                    else:
                        phys_perf -= prob

        if len(to_remove):
            for sv, p in to_add.items():
                trimmed_svd[sv] += p
                max_p = max(trimmed_svd[sv], max_p)

            p_threshold = self._get_prob_threshold(max_p)
            trimmed_svd = SVDistribution({state: pr for state, pr in trimmed_svd.items()
                                          if pr > p_threshold and state not in to_remove})

        has_superposed_states = any(len(sv) > 1 for sv in trimmed_svd)

        return trimmed_svd, p_threshold, has_superposed_states, phys_perf

    def probs_svd(self,
                  input_dist: SVDistribution | tuple[Source, FockState],
                  detectors: list[IDetector] = None,
                  progress_callback: ProgressCallback = None) -> dict[str, Any]:
        """
        Compute the probability distribution from a SVDistribution input and as well as performance scores

        :param input_dist: A state vector distribution describing the input to simulate
        :param detectors: An optional list of detectors
        :param progress_callback: A function with the signature `func(progress: float, message: str)`

        :return: A dictionary of the form { "results": BSDistribution, "physical_perf": float, "logical_perf": float }

            * results is the post-selected output state distribution
            * physical_perf is the performance computed from the detected photon filter
            * logical_perf is the performance computed from the post-selection
        """
        if not check_heralds_detectors(self._heralds, detectors):
            return self.format_results(BSDistribution(), 1, 0)

        if isinstance(input_dist, SVDistribution):
            svd, p_threshold, has_superposed_states, physical_perf = self._preprocess_svd(input_dist)
            n = input_dist.n_max
        else:
            svd, p_threshold, physical_perf = self._preprocess_iterator(input_dist)
            has_superposed_states = False
            n = input_dist[1].n
            if input_dist[0].partially_distinguishable:
                n *= 2

        is_pnr = get_detection_type(detectors) == DetectionType.PNR

        if detectors is not None:
            self._no_mask_heralded_modes = [m for m, d in enumerate(detectors) if
                                            self._heralds.get(m, None) == 0 and d is not None and d.efficiency < 1]

        self.init_use_mask(is_pnr)

        if is_pnr:
            prog_cb = progress_callback
        else:
            prog_cb = partial_progress_callable(progress_callback, max_val=self.detector_cb_start)

        self._logical_perf = 0

        # All the modes where the mask must apply a "at least" rule
        non_pnr_detector_modes = [m for m, d in enumerate(detectors)
                                  if d is not None
                                  and d.type != DetectionType.PNR
                                  and self._heralds.get(m, 0) > 0] \
            if self._can_use_mask and detectors else None

        if has_superposed_states:
            res = self._probs_svd_generic(svd, p_threshold, non_pnr_detector_modes, prog_cb)
        else:
            res = self._probs_svd_fast(svd, p_threshold, non_pnr_detector_modes, prog_cb)

        if self._logical_perf > 0 and physical_perf > 0:
            self._logical_perf /= physical_perf

        if not len(res):
            return self.format_results(res, physical_perf, 0)

        if detectors:
            prog_cb = partial_progress_callable(progress_callback, min_val=self.detector_cb_start)
            res, phys_perf = simulate_detectors(res, detectors, self.min_detected_photons_filter,
                                                p_threshold, self._heralds if not self._compute_physical_logical_perf else {},
                                                prog_cb)
            physical_perf *= phys_perf

        res, logical_perf_contrib = post_select_distribution(res, self._postselect, self._heralds, self._keep_heralds)
        self._logical_perf *= logical_perf_contrib

        self._no_mask_heralded_modes = []

        self.log_resources(sys._getframe().f_code.co_name, {'n': n})
        return self.format_results(res, physical_perf, self._logical_perf)

    def _setup_heralds(self, n=None, non_pnr_detector_modes=None):
        # Set up a mask corresponding to heralds:
        mask_str = ""
        for i in range(self._backend._circuit.m):
            if i in self._heralds and i not in self._no_mask_heralded_modes:
                herald_expectation = self._heralds[i]
                if herald_expectation >= 32:  # FsMask limitation
                    raise ValueError("Cannot simulate an herald expecting more than 31 detected photons")
                # Encodes expected photon count from 0x30 to 0x4F ASCII characters
                mask_str += f"{chr(0x30 + herald_expectation)}"
            else:
                mask_str += " "
        self._backend.set_mask(mask_str, n, non_pnr_detector_modes)

    def init_use_mask(self, is_pnr) -> None:
        self._can_use_mask = (any(m not in self._no_mask_heralded_modes for m in self._heralds)
                              and (is_pnr or not self._compute_physical_logical_perf))

    def use_mask(self, n=None, non_pnr_detector_modes=None):
        if self._can_use_mask:
            self._setup_heralds(n, non_pnr_detector_modes)
        elif self._backend._masks_str is not None:
            self._backend.clear_mask()

    def _best_n(self, n_ext: int, n_own: int) -> int:
        """Computes the number of photons to use in the mask for a given state to simulate.
        If n_ext >= n_own + n_heralds, we get all the Fock space in the result.

        :param n_ext: Number of photons of the state containing the state to simulate.
        :param n_own: Number of photons in the state to simulate.
        """
        return min(n_ext, n_own + self._n_heralds) if self._can_use_mask else n_own + self._n_heralds

    def probs_density_matrix(self, dm: DensityMatrix) -> dict:
        """
        gives the output probability distribution, after evolving some density matrix through the simulator
        :param dm: the input DensityMatrix

        :return: A dictionary of the form { "results": BSDistribution, "physical_perf": float, "logical_perf": float }

            * results is the post-selected output state distribution
            * physical_perf is the performance computed from the detected photon filter
            * logical_perf is the performance computed from the post-selection
        """
        if not isinstance(dm, DensityMatrix):
            raise TypeError(f"dm must be a DensityMatrix object, {type(dm)} was given")

        # The circuit preserves the number of photons, so the physical filter can be applied on the input
        physical_perf = 1
        for fs, prob in zip(dm.inverse_index, dm.mat.diagonal().real):
            if fs.n < self.min_detected_photons_filter:
                physical_perf -= prob
        physical_perf = max(physical_perf, 0)  # Avoids negative values due to rounding errors

        input_list = self._get_density_matrix_input_list(dm)
        output_index = self._get_density_matrix_output_index(dm)
        u_evolve = self._construct_evolve_operator(input_list, dm, output_index)

        # Diagonal of u_evolve @ dm.mat @ u_evolve^dagger
        probs = (u_evolve @ dm.mat).multiply(u_evolve.conj()).sum(axis=1).real

        n_removed = 0 if self._keep_heralds else self._n_heralds
        res_bsd = BSDistribution()
        for fs, idx in output_index.items():
            if probs[idx] > 0 and fs.n + n_removed >= self.min_detected_photons_filter:
                res_bsd[fs] = probs[idx]

        self._logical_perf = 0
        if len(res_bsd):
            self._logical_perf = sum(res_bsd.values()) / physical_perf
            res_bsd.normalize()
        return self.format_results(res_bsd, physical_perf, self._logical_perf)

    def _evolve_no_compute(self, decomposed_input, n_photons):
        """Uses the cached results to compute the evolution of the state described in decomposed_input"""
        result_sv = StateVector()
        for probampli, instate_map, n in decomposed_input:
            reslist = []
            for annot in instate_map:
                in_s = instate_map[annot]
                if in_s.n == 0:
                    reslist.append(in_s)
                    continue
                reslist.append(_inject_annotation(self._evolve[(in_s, self._best_n(n, in_s.n))], annot))
            # Recombine results for one basic state input
            evolved_in_s = reslist.pop(0)
            for sv in reslist:
                evolved_in_s = _merge_sv(evolved_in_s, sv)
                self.DEBUG_merge_count += 1
            result_sv += evolved_in_s * probampli

        # result_sv is normalized here
        result_sv, self._logical_perf = post_select_statevector(result_sv, self._postselect, self._heralds,
                                                                self._keep_heralds)
        self.log_resources("evolve", {
            'n': n_photons if isinstance(n_photons, int) else max(n_photons)})
        return result_sv

    def _prepare_decomposed_input(self, input_state: SVDistribution):
        """Decay input to a list of basic states without annotations and evolve each of them"""
        decomposed_input = [(pa, _annot_state_mapping(st), max(sv.n)) for sv in input_state
                            for st, pa in sv]
        input_list = [(FockState(t[1][annot]), self._best_n(t[2], t[1][annot].n)) for t in decomposed_input for annot in t[1]]

        self._evolve_cache_with_n(set(input_list))

        return decomposed_input

    def evolve(self, input_state: BasicState | StateVector) -> StateVector:
        """
        Evolve a state through the circuit.
        If the simulator has logical selection, the performance for this input state is stored in self.logical_perf,
        and only the states matching the logical selection are kept.

        :param input_state: The input fock state or state vector
        :return: The output state vector
        """
        decomposed_input = self._prepare_decomposed_input(SVDistribution(input_state))

        result_sv = self._evolve_no_compute(decomposed_input, input_state.n)
        return result_sv

    def evolve_svd(self,
                   svd: SVDistribution | StateVector | BasicState,
                   progress_callback: ProgressCallback = None) -> dict:
        """
        Compute the SVDistribution evolved through a linear optics circuit

        :param svd: The input StateVector distribution
        :param progress_callback: A function with the signature `func(progress: float, message: str)`
        :return: A dictionary of the form { "results": SVDistribution, "physical_perf": float, "logical_perf": float }

            * results is the post-selected output SVDistribution
            * physical_perf is the performance computed from the detected photon filter
            * logical_perf is the performance computed from the post-selection
        """
        if not isinstance(svd, SVDistribution):
            svd = SVDistribution(svd)

        self.init_use_mask(True)  # No detectors when using evolve

        self._prepare_decomposed_input(svd)

        global_perf = 0
        physical_perf = 0
        new_svd = SVDistribution()
        for idx, (sv, p) in enumerate(svd.items()):
            # It is intended to reject if any of the component doesn't have enough photons
            if min(sv.n) >= self.min_detected_photons_filter:
                decomposed_input = [(pa, _annot_state_mapping(st), max(sv.n)) for st, pa in sv]
                new_sv = self._evolve_no_compute(decomposed_input, sv.n)
                success_prob = p * self._logical_perf
                global_perf += success_prob
                if new_sv.m != 0:
                    new_svd[new_sv] += success_prob
                physical_perf += p
            if progress_callback:
                exec_request = progress_callback((idx + 1) / len(svd), 'evolve_svd')
                if cancel_requested(exec_request):
                    raise RuntimeError("Cancel requested")
        self._logical_perf = global_perf / physical_perf if physical_perf != 0 else 0
        if len(new_svd):
            new_svd.normalize()
        return self.format_results(new_svd, physical_perf, self._logical_perf)

    def evolve_density_matrix(self, dm: DensityMatrix) -> DensityMatrix:
        """
        Compute the DensityMatrix evolved from "dm" through a linear optics circuit.
        If the simulator has logical selection, the performance is stored in self.logical_perf, and only the states
        matching the logical selection are kept. In that case, the resulting DensityMatrix is normalized.

        :param dm: The density Matrix to evolve
        :return: The evolved DensityMatrix. If the simulator discards the heralds, it does not contain the heralded modes
        """
        if self._backend._masks_str is not None:
            self._backend.clear_mask()

        if not isinstance(dm, DensityMatrix):
            raise TypeError(f"dm must be of DensityMatrix type, {type(dm)} was given")

        # Establishing the set of FockState to evolve
        input_list = self._get_density_matrix_input_list(dm)

        output_index = self._get_density_matrix_output_index(dm)
        u_evolve = self._construct_evolve_operator(input_list, dm, output_index)

        inter_matrix = u_evolve @ extract_upper_triangle(dm.mat) @ u_evolve.T.conj()
        out_matrix = inter_matrix + inter_matrix.T.conjugate(copy=False)

        self._logical_perf = 1
        if self._heralds or self._postselect.has_condition:
            selected = out_matrix.trace().real
            self._logical_perf = selected / dm.mat.trace().real
            if selected > 0:
                out_matrix = out_matrix / selected

        return DensityMatrix(out_matrix, index=output_index, check_hermitian=False)

    def _get_density_matrix_output_index(self, dm: DensityMatrix) -> FockBasis:
        """
        get the basis in which the evolved DensityMatrix is expressed
        """
        if self._heralds and not self._keep_heralds:
            return FockBasis(dm.m - len(self._heralds), max(dm.n_max - self._n_heralds, 0))
        return dm.index

    def _construct_evolve_operator(self, input_list: list[BasicState], dm: DensityMatrix,
                                   output_index: FockBasis) -> csc_array:
        """
            construct the evolution operator needed to perform evolve_density_matrix.
            If the simulator has logical selection, the operator includes the projection on the selected states.
            Stores it in a csc sparse_matrix
        """

        u_evolve_data = []
        u_evolve_indices = []
        u_evolve_indptr = [0]
        nnz_count = 0
        for i, fs in enumerate(dm.inverse_index):
            if fs in input_list:
                output_sv = self.evolve(fs)
                # evolve normalizes the selected state: restore its weight relative to the other input states
                weight = sqrt(self._logical_perf)
                for state, amplitude in output_sv:
                    u_evolve_data.append(weight * amplitude)
                    u_evolve_indices.append(output_index[state])
                    nnz_count += 1
            u_evolve_indptr.append(nnz_count)

        # Here we use csc array, because it is constructed row by row
        u_evolve = csc_array((u_evolve_data,
                              u_evolve_indices,
                              u_evolve_indptr),
                             shape=(len(output_index), dm.size))
        return u_evolve

    @staticmethod
    def _get_density_matrix_input_list(dm: DensityMatrix) -> list:
        """
        get the list of Fockstates on which a DensityMatrix is embedded
        """
        input_list = []
        for k in range(dm.size):
            if dm.mat[k, k] != 0:
                input_list.append(dm.inverse_index[k])
        return input_list

    def log_resources(self, method: str, extra_parameters: dict):
        """Log resources of the simulator

        :param method: name of the method used
        :param extra_parameters: extra parameters to log

            Extra parameter can be:

                - n
        """
        extra_parameters = {key: value for key, value in extra_parameters.items() if value is not None}
        my_dict = {
            'layer': 'Simulator',
            'backend': self._backend.name,
            'm': self._backend._circuit.m,
            'method': method
        }
        if extra_parameters:
            my_dict.update(extra_parameters)
        get_logger().log_resources(my_dict)



class ExqaliburSimulator(Simulator):
    """
    Simulates a probability distribution. It takes noise and post-processing (heralds,
    post-selection, detector characteristics) into account.

    This particular simulator runs exclusively using exqalibur methods for an even faster computation.

    :param backend: Instance of a probability-capable exqalibur-wrapped back-end
    """

    def __init__(self, backend: ExqaliburBackendWrapper):
        assert isinstance(backend, ExqaliburBackendWrapper) and isinstance(backend, AStrongSimulationBackend),\
            "The given backend must be an Exqalibur backend wrapper and a Probability backend."
        super().__init__(backend)
        self._sim = xq.StrongSimulator(backend.get_exqalibur_backend())

    def _set_detectors(self, detector_list: list[IDetector | None] | None):
        if detector_list is None:
            self._sim.set_detectors([])
        else:
            l = []
            for d in detector_list:
                l.append(serialize_binary(d) if d is not None else "")
            self._sim.set_detectors(l)

    def keep_heralds(self, value: bool):
        super().keep_heralds(value)
        self._sim.keep_heralds = value

    def compute_physical_logical_perf(self, value: bool):
        super().compute_physical_logical_perf(value)
        self._sim.differentiate_perf = value

    def set_min_detected_photons_filter(self, value: int):
        super().set_min_detected_photons_filter(value)
        self._sim.min_photons_filter = value

    def set_heralds(self, value: dict[int, int]):
        super().set_heralds(value)
        self._sim.heralds = value

    def set_selection(self,
                      min_detected_photons_filter: int = None,
                      postselect: PostSelect = None,
                      heralds: dict[int, int] = None):
        super().set_selection(min_detected_photons_filter, postselect, heralds)
        self._sim.postselect = postselect or PostSelect()

    def set_postselection(self, postselect: PostSelect):
        super().set_postselection(postselect)
        self._sim.postselect = postselect

    def clear_postselection(self):
        super().clear_postselection()
        self._sim.postselect = PostSelect()

    @property
    def callback_interval(self):
        """
        The minimal time between two callback calls, in seconds.
        Too small values may involve slowdown, while too big values may involve imprecise progress monitoring.
        """
        return self._sim.callback_interval

    @callback_interval.setter
    def callback_interval(self, value):
        self._sim.callback_interval = value

    @Simulator.precision.setter
    def precision(self, value: float):
        Simulator.precision.fset(self, value)
        self._sim.rel_precision = value

    def probs_svd(self,
                input_dist: SVDistribution | tuple[Source, FockState],
                detectors: list[IDetector | None] = None,
                progress_callback: ProgressCallback = None) -> dict:
        """
        Compute the probability distribution from a SVDistribution input and as well as performance scores

        :param input_dist: A state vector distribution describing the input to simulate
        :param detectors: An optional list of detectors
        :param progress_callback: A function with the signature `func(progress: float, message: str)`

        :return: A dictionary of the form { "results": BSDistribution, "physical_perf": float, "logical_perf": float }

            * results is the post-selected output state distribution
            * physical_perf is the performance computed from the detected photon filter
            * logical_perf is the performance computed from the post-selection
        """
        if not check_heralds_detectors(self._heralds, detectors):
            return self.format_results(BSDistribution(), 1, 0)

        if progress_callback is not None:
            self._sim.progress_callback = lambda prog, msg: cancel_requested(progress_callback(prog, msg))
        else:
            self._sim.progress_callback = None

        self._set_detectors(detectors)

        try:
            if isinstance(input_dist, tuple):
                n = input_dist[1].n
                res = self._sim.probs_svd(input_dist[0]._source, input_dist[1])
            else:
                n = input_dist.n_max
                res = self._sim.probs_svd(input_dist)
        except RuntimeError as e:
            if "empty distribution" in str(e):
                res = xq.FSFunction()
            else:
                raise

        res = BSDistribution(res)
        self._logical_perf = self._sim.get_logical_perf()

        self.log_resources(sys._getframe().f_code.co_name, {'n': n})
        return self.format_results(res, self._sim.get_physical_perf(), self._logical_perf)
