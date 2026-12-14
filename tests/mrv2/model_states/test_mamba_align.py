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

"""Prefix caching's Mamba state moves (mamba_align.py) on upstream's MambaHybridModelState."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MambaSpec
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from spyre_inference.custom_ops.utils import convert, row_outermost_layout
from spyre_inference.v1.worker.spyre.model_states import mamba_align, spyre_model_state_cls

from .state_fakes import make_config, make_input_batch

BLOCK = 512
SLOTS = 48
# Two GatedDeltaNet-like groups at one offset, sharing their (conv, ssm) tensors, and a
# group at another offset with a conv state of its own.
GDN_SHAPES = ((3, 64), (2, 64))
CONV_SHAPES = ((3, 128),)
GROUPS = [("gdn.0", GDN_SHAPES), ("gdn.1", GDN_SHAPES), ("conv.0", CONV_SHAPES)]

DEVICES = [
    "cpu",
    pytest.param(
        "spyre",
        marks=[
            pytest.mark.spyre_device,
            pytest.mark.skipif(not spyre_available(), reason="needs a Spyre card"),
        ],
    ),
]


def _state(shape: tuple[int, ...], device: str) -> torch.Tensor:
    """Slot ``s`` holds the value ``s``, exact in fp16."""
    full = (SLOTS, *shape)
    host = torch.arange(SLOTS, dtype=torch.float16).view(SLOTS, *[1] * len(shape)).expand(full)
    if device == "cpu":
        return host.clone()
    return convert(
        host.contiguous(), device=device, device_layout=row_outermost_layout(full, host.dtype)
    )


def _model_state(device: str):
    config = make_config()
    config.cache_config = SimpleNamespace(
        cache_dtype="auto",
        block_size=BLOCK,
        mamba_cache_mode="align",
        mamba_block_size=BLOCK,
        use_kda_recoverssm=False,
        use_replayssm=False,
    )
    config.use_flashinfer_replayssm = False
    config.num_speculative_tokens = 0
    gdn = tuple(_state(s, device) for s in GDN_SHAPES)
    conv = tuple(_state(s, device) for s in CONV_SHAPES)
    config.compilation_config.static_forward_context = {
        "gdn.0": SimpleNamespace(kv_cache=gdn),
        "gdn.1": SimpleNamespace(kv_cache=gdn),
        "conv.0": SimpleNamespace(kv_cache=conv),
    }
    groups = [
        KVCacheGroupSpec(
            [name],
            MambaSpec(
                block_size=BLOCK,
                shapes=shapes,
                dtypes=(torch.float16,) * len(shapes),
                mamba_cache_mode="align",
            ),
        )
        for name, shapes in GROUPS
    ]
    kv_cache_config = KVCacheConfig(num_blocks=SLOTS, kv_cache_tensors=[], kv_cache_groups=groups)
    state = spyre_model_state_cls(MambaHybridModelState)(
        config,  # ty: ignore[invalid-argument-type]
        nn.Module(),
        None,
        torch.device("cpu"),
        torch.device(device),  # ty: ignore[too-many-positional-arguments]
    )
    state.initialize_kv_cache(kv_cache_config, None)  # ty: ignore[invalid-argument-type]
    return state, kv_cache_config, (*gdn, *conv)


@pytest.mark.parametrize("device", DEVICES)
def test_a_step_into_a_new_block_carries_each_groups_state_there(monkeypatch, device):
    """The block a step leaves keeps the state at its boundary for prefix hits, and the
    new one starts from it; nothing else changes. Three of the five rows cross, which
    pads the copy to the bucket of 4 with null-block rows."""
    if device == "cpu":
        monkeypatch.setattr(mamba_align, "_copy_compiled", mamba_align._copy_slots)
    state, kv_cache_config, tensors = _model_state(device)
    # Rows: a second prefill chunk, a decode onto a block boundary, a prefix hit's
    # first chunk, a decode inside its block, a new request.
    computed = [BLOCK, 2 * BLOCK, 2 * BLOCK, BLOCK + 100, 0]
    query_lens = [BLOCK, 1, 300, 1, 300]
    previous = [0, 1, 1, 1, -1]
    current = [1, 2, 2, 1, 0]
    state._mamba_state_idx_gpu[: len(previous)] = torch.tensor(previous)
    # Block ids are unique across groups, as the engine hands them out.
    tables = tuple(
        torch.arange(1, 1 + 5 * 3, dtype=torch.int32).view(5, 3) + 15 * g for g in range(3)
    )
    before = [t.cpu() for t in tensors]

    state.preprocess_state(
        make_input_batch(query_lens, num_computed=computed),
        tables,
        kv_cache_config,
        torch.tensor(computed, dtype=torch.int32),
    )

    assert state._mamba_state_idx_gpu[:5].tolist() == current
    owners = {0: (0, 1), 1: (0, 1), 2: (2,)}  # tensor -> groups whose layers hold it
    for i, tensor in enumerate(tensors):
        expected = before[i].clone()
        for group in owners[i]:
            for row in (0, 1, 2):
                src = tables[group][row, previous[row]]
                expected[tables[group][row, current[row]]] = before[i][src]
        assert torch.equal(tensor.cpu(), expected)
