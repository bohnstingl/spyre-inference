# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SPDX-License-Identifier: Apache-2.0

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler

from spyre_inference import envs
from spyre_inference.v1.core.vision_slices import SpyreVisionSliceConnector


class TorchSpyreScheduler(Scheduler):
    """V1 scheduler that caps how many sequences may prefill in one batch.

    Prefill attention runs one kernel per sequence, padding each to its own query bucket, so
    the short leftover chunk upstream uses to top up a batch costs a full-width
    prefill however few tokens it carries.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Pooling runners never decode, so there is no leftover chunk to avoid and
        # serialising their prefills only gives up batching.
        self.max_num_partial_prefills = (
            0
            if self.vllm_config.model_config.runner_type == "pooling"
            else envs.SPYRE_MAX_NUM_PARTIAL_PREFILLS
        )
        # Upstream builds the connector before it has a scheduler to hand it.
        if isinstance(self.ec_connector, SpyreVisionSliceConnector):
            self.ec_connector.bind_scheduler(self)
        self._aligned_chunk_starved = False

    def reset_encoder_cache(self) -> None:
        super().reset_encoder_cache()
        # Upstream doesn't tell the connector, whose passes ran on the old weights. vLLM main
        # calls ec_connector.reset() here itself (not in v0.34); drop this at that bump.
        if isinstance(self.ec_connector, SpyreVisionSliceConnector):
            self.ec_connector.reset()

    def _mamba_block_aligned_split(self, request, num_new_tokens: int, *args, **kwargs) -> int:
        num_tokens = super()._mamba_block_aligned_split(request, num_new_tokens, *args, **kwargs)
        if num_tokens == 0 and num_new_tokens > 0:
            self._aligned_chunk_starved = True
        return num_tokens

    def schedule(self, *args, **kwargs) -> SchedulerOutput:
        # Under Mamba prefix caching a chunk that stops short of the prompt's end must end on
        # a block boundary. Spyre's step budget (at most 512 tokens) is no larger than a
        # hybrid's block, so beside any decode such a chunk is cut to nothing, and the
        # waiting queue stops at it. After a step where that happened, the decodes sit one
        # step out and the chunk gets the whole budget; they run again the step after.
        starved, self._aligned_chunk_starved = self._aligned_chunk_starved, False
        held = {id(r) for r in self.running if not r.is_prefill_chunk} if starved else set()
        if not held:
            return self._schedule_capped(*args, **kwargs)
        running = self.running
        self.running = [r for r in running if id(r) not in held]
        max_num_active_reqs = self.max_num_active_reqs
        self.max_num_active_reqs -= len(held)
        try:
            return self._schedule_capped(*args, **kwargs)
        finally:
            self.max_num_active_reqs = max_num_active_reqs
            # Starving again here must not hold the decodes a second step in a row.
            self._aligned_chunk_starved = False
            # Back in their places; admissions after them, preemptions dropped.
            kept = held | {id(r) for r in self.running}
            before = {id(r) for r in running}
            self.running = [r for r in running if id(r) in kept] + [
                r for r in self.running if id(r) not in before
            ]

    def _schedule_capped(self, *args, **kwargs) -> SchedulerOutput:
        if self.max_num_partial_prefills <= 0:
            return super().schedule(*args, **kwargs)

        prefilling = sum(
            request.num_computed_tokens < request.num_prompt_tokens for request in self.running
        )
        free_slots = max(self.max_num_partial_prefills - prefilling, 0)
        # The waiting loop re-reads this every iteration and appends one request per
        # admission, so a lowered cap stops it after `free_slots` of them while still
        # letting it skip candidates. Steps that preempt skip the loop entirely.
        # Lower the admission cap, not max_num_running_reqs: since 0.31 the loop gates
        # on max_num_active_reqs, and max_num_running_reqs is the runner slot count
        # that `assert len(self.running) <= ...` checks after the loop.
        max_num_active_reqs = self.max_num_active_reqs
        self.max_num_active_reqs = min(
            max_num_active_reqs,
            len(self.running) + self.num_waiting_for_streaming_input + free_slots,
        )
        try:
            return super().schedule(*args, **kwargs)
        finally:
            self.max_num_active_reqs = max_num_active_reqs
