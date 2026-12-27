# Copyright 2026 Limx Dynamics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import time
import traceback
from dataclasses import dataclass
from threading import Event, Lock, Thread
from types import SimpleNamespace

import numpy as np
# Extracted for offline Ball simulation. Unrelated runner imports omitted.

@dataclass
class OliRTCInferenceRequest:
    """Snapshot of the active Oli action chunk at inference start."""

    prefix_actions: np.ndarray | None
    prefix_len: int
    remaining_actions: int
    active_chunk_id: int | None
    active_index_at_request: int
    prefix_processed_actions: np.ndarray | None = None


class OliRTCChunkScheduler:
    """Oli-specific active/pending scheduler for asynchronous RTC.

    Oli publishes at the model action rate and does not interpolate actions,
    so normalized model actions and denormalized robot actions share the same
    time index. Keeping this scheduler local avoids coupling Oli execution to
    the Teleop02 runner or its WBT interpolation/state-machine behavior.
    """

    def __init__(self, remaining_actions_threshold: int,
                 rtc_prefix_length: int):
        self.remaining_actions_threshold = max(
            0, int(remaining_actions_threshold))
        self.rtc_prefix_length = max(0, int(rtc_prefix_length))
        self.lock = Lock()

        self.active_original: np.ndarray | None = None
        self.active_processed: np.ndarray | None = None
        self.active_index = 0
        self.active_chunk_id: int | None = None

        self.pending_original: np.ndarray | None = None
        self.pending_processed: np.ndarray | None = None
        self.pending_start_index = 0
        self.pending_activation_index: int | None = None
        self.pending_chunk_id: int | None = None

        self._inference_in_flight = False
        self._last_commit_debug = {}

    def _remaining_active_locked(self) -> int:
        if self.active_processed is None:
            return 0
        return max(0, len(self.active_processed) - self.active_index)

    def _pending_executable_locked(self) -> int:
        if self.pending_processed is None:
            return 0
        return max(0, len(self.pending_processed) - self.pending_start_index)

    def _remaining_before_switch_locked(self) -> int:
        if self.active_processed is None:
            return 0
        if (self.pending_processed is None
                or self.pending_activation_index is None):
            return self._remaining_active_locked()
        return max(0, self.pending_activation_index - self.active_index)

    def _activate_pending_locked(self) -> None:
        if self.pending_processed is None or self.pending_original is None:
            self.active_original = None
            self.active_processed = None
            self.active_index = 0
            self.active_chunk_id = None
            return

        self.active_original = self.pending_original
        self.active_processed = self.pending_processed
        self.active_index = min(self.pending_start_index,
                                len(self.active_processed))
        self.active_chunk_id = self.pending_chunk_id

        self.pending_original = None
        self.pending_processed = None
        self.pending_start_index = 0
        self.pending_activation_index = None
        self.pending_chunk_id = None

    def prepare_inference_request(
            self, use_rtc: bool) -> OliRTCInferenceRequest | None:
        with self.lock:
            if self._inference_in_flight:
                return None

            # Match pop_next's exhausted-buffer transition before recording
            # the request identity. Otherwise the actor clears the old ID
            # while a prefix-free refill runs, and that refill is discarded.
            if self._remaining_before_switch_locked() <= 0:
                self._activate_pending_locked()
            remaining_actions = self._remaining_active_locked()
            should_request = False
            if self.active_processed is None:
                should_request = True
            elif remaining_actions <= 0:
                should_request = self.pending_processed is None
            elif (self.pending_processed is None
                  and remaining_actions <= self.remaining_actions_threshold):
                if use_rtc and remaining_actions < self.rtc_prefix_length:
                    return None
                should_request = True

            if not should_request:
                return None

            prefix_actions = None
            prefix_processed_actions = None
            prefix_len = 0
            if (use_rtc and self.active_original is not None
                    and remaining_actions >= self.rtc_prefix_length
                    and self.rtc_prefix_length > 0):
                start = self.active_index
                stop = start + self.rtc_prefix_length
                prefix_actions = self.active_original[start:stop].copy()
                prefix_processed_actions = self.active_processed[
                    start:stop].copy()
                prefix_len = len(prefix_actions)
                if prefix_len == 0:
                    prefix_actions = None
                    prefix_processed_actions = None

            self._inference_in_flight = True
            return OliRTCInferenceRequest(
                prefix_actions=prefix_actions,
                prefix_processed_actions=prefix_processed_actions,
                prefix_len=prefix_len,
                remaining_actions=remaining_actions,
                active_chunk_id=self.active_chunk_id,
                active_index_at_request=self.active_index,
            )

    def commit_inference_result(self,
                                request: OliRTCInferenceRequest,
                                original_actions: np.ndarray,
                                processed_actions: np.ndarray,
                                chunk_id: int | None = None) -> bool:
        with self.lock:
            self._inference_in_flight = False
            if request.active_chunk_id != self.active_chunk_id:
                self._last_commit_debug = {
                    'reason': 'active_chunk_changed',
                    'request_active_chunk_id': request.active_chunk_id,
                    'current_active_chunk_id': self.active_chunk_id,
                    'request_prefix_len': request.prefix_len,
                    'request_active_index': request.active_index_at_request,
                    'current_active_index': self.active_index,
                }
                return False

            clipped_prefix_len = min(
                max(0, request.prefix_len), len(original_actions))
            executed_since_request = max(
                0, self.active_index - request.active_index_at_request)
            if executed_since_request > clipped_prefix_len:
                self._last_commit_debug = {
                    'reason': 'prefix_window_passed',
                    'request_prefix_len': request.prefix_len,
                    'clipped_prefix_len': clipped_prefix_len,
                    'executed_since_request': executed_since_request,
                    'request_active_index': request.active_index_at_request,
                    'current_active_index': self.active_index,
                }
                return False

            if executed_since_request == clipped_prefix_len:
                self.active_original = original_actions.copy()
                self.active_processed = processed_actions.copy()
                self.active_index = clipped_prefix_len
                self.active_chunk_id = chunk_id
                self.pending_original = None
                self.pending_processed = None
                self.pending_start_index = 0
                self.pending_activation_index = None
                self.pending_chunk_id = None
                self._last_commit_debug = {
                    'reason': 'accepted_replace_active',
                    'request_prefix_len': request.prefix_len,
                    'executed_since_request': executed_since_request,
                    'active_index': self.active_index,
                }
                return True

            self.pending_original = original_actions.copy()
            self.pending_processed = processed_actions.copy()
            self.pending_start_index = clipped_prefix_len
            self.pending_activation_index = (
                request.active_index_at_request + clipped_prefix_len)
            self.pending_chunk_id = chunk_id
            self._last_commit_debug = {
                'reason': 'accepted_pending',
                'request_prefix_len': request.prefix_len,
                'executed_since_request': executed_since_request,
                'pending_start_index': self.pending_start_index,
                'pending_activation_index': self.pending_activation_index,
            }
            return True

    def cancel_inference_request(self) -> None:
        with self.lock:
            self._inference_in_flight = False

    def last_commit_debug(self) -> dict:
        with self.lock:
            return dict(self._last_commit_debug)

    def pop_next(self) -> tuple[np.ndarray | None, int | None]:
        with self.lock:
            if (self.pending_processed is not None
                    and self.pending_activation_index is not None
                    and self.active_index >= self.pending_activation_index):
                self._activate_pending_locked()

            if self._remaining_before_switch_locked() <= 0:
                self._activate_pending_locked()
            if self._remaining_before_switch_locked() <= 0:
                return None, self.active_chunk_id

            action = self.active_processed[self.active_index].copy()
            chunk_id = self.active_chunk_id
            self.active_index += 1
            return action, chunk_id

    def qsize(self) -> int:
        with self.lock:
            return (self._remaining_before_switch_locked() +
                    self._pending_executable_locked())
