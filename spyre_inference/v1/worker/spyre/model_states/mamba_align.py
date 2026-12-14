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

"""MRV2: Mamba prefix caching (``mamba_cache_mode="align"``) on Spyre
(vllm/v1/worker/gpu/model_states/mamba_hybrid.py:MambaHybridModelState).

In align mode a request's running state lives in the block of the column its step ends
in, so the block it leaves keeps the state at that block boundary for later prefix hits.
Upstream moves the state between columns with Triton kernels on raw state pointers. Here
the column bookkeeping runs on the host and a compiled kernel per state tensor copies
the slots on Spyre. The Mamba layers at one KVCacheTensor offset share their state
tensors (kv_cache_setup.allocate_spyre_kv_caches) and block ids are unique across
groups, so one copy per tensor moves the slots of every group.

The layers read and write the slot the metadata builders pick
(``mamba_get_block_table_tensor``), as in the ``none`` mode.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheConfig

from spyre_inference.custom_ops.mamba_utils import decode_buckets
from spyre_inference.custom_ops.utils import convert
from spyre_inference.v1.worker import compile_guard


def _copy_slots(state: torch.Tensor, slots: torch.Tensor) -> None:
    """``slots`` [2, N]: copy state slot ``slots[0, i]`` to ``slots[1, i]``."""
    state[slots[1]] = state[slots[0]]


_copy_compiled = torch.compile(_copy_slots, dynamic=False)
compile_guard.watch(_copy_slots, "Mamba prefix-cache state copy kernel")


class SpyreMambaAlignMixin:
    """MRV2: MambaHybridModelState's align-mode state moves, on Spyre."""

    # Each state tensor with the groups whose layers hold it; empty outside align mode.
    spyre_state_copies: tuple[tuple[torch.Tensor, tuple[int, ...]], ...] = ()
    spyre_copy_buckets: tuple[int, ...] = ()

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig, block_tables: Any) -> None:
        if not self._align_mode:
            super().initialize_kv_cache(kv_cache_config, block_tables)
            return
        group_ids, _ = self._get_mamba_group_info(kv_cache_config)
        static_ctx = self.vllm_config.compilation_config.static_forward_context
        copies: dict[int, tuple[torch.Tensor, dict[int, None]]] = {}
        for group_id in group_ids:
            for layer_name in kv_cache_config.kv_cache_groups[group_id].layer_names:
                for state in static_ctx[layer_name].kv_cache:
                    copies.setdefault(id(state), (state, {}))[1][group_id] = None
        self.spyre_state_copies = tuple((state, tuple(groups)) for state, groups in copies.values())
        self.spyre_copy_buckets = tuple(decode_buckets(self.max_num_reqs))

    def preprocess_state(
        self,
        input_batch: Any,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        if not self._align_mode:
            super().preprocess_state(
                input_batch, block_tables, kv_cache_config, num_computed_tokens
            )
            return
        num_reqs = input_batch.num_reqs
        if num_reqs == 0:
            return
        _, mamba_spec = self._get_mamba_group_info(kv_cache_config)
        block_size = mamba_spec.block_size
        req_indices = input_batch.idx_mapping_np[:num_reqs]
        state_idx = self._mamba_state_idx_gpu.numpy()
        previous = state_idx[req_indices].copy()
        query_lens = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])
        computed_after = num_computed_tokens.numpy()[req_indices] + query_lens
        current = (computed_after + block_size - 1) // block_size - 1
        state_idx[req_indices] = current
        # Speculative decoding is rejected, so no accepted-token offset to reset.
        rows = np.flatnonzero((previous >= 0) & (previous != current))
        if rows.size == 0:
            return
        # Padded rows copy the null block onto itself.
        pad = next(b for b in self.spyre_copy_buckets if b >= rows.size) - rows.size
        uploads: dict[tuple[int, ...], torch.Tensor] = {}
        for state, group_ids in self.spyre_state_copies:
            if group_ids not in uploads:
                slots = np.full((2, len(group_ids), rows.size + pad), NULL_BLOCK_ID)
                for i, group_id in enumerate(group_ids):
                    table = block_tables[group_id].numpy()
                    slots[0, i, : rows.size] = table[rows, previous[rows]]
                    slots[1, i, : rows.size] = table[rows, current[rows]]
                # One upload for both rows, split in-graph: each upload blocks the host.
                uploads[group_ids] = convert(
                    torch.from_numpy(slots.reshape(2, -1)), device=state.device
                )
            _copy_compiled(state, uploads[group_ids])

    def warm_state_copies(self) -> None:
        """Compile the copy at every bucket of every state tensor, on the null block."""
        for state, group_ids in self.spyre_state_copies:
            for bucket in self.spyre_copy_buckets:
                null = torch.full((2, bucket * len(group_ids)), NULL_BLOCK_ID, dtype=torch.int64)
                _copy_compiled(state, convert(null, device=state.device))
