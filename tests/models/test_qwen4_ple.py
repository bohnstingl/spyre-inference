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

"""Qwen4's PLE convolution kernels and hyper-connections against fp32 references.

The convolution kernels read and write the state slots in-graph, so each case checks the
slots it updated and that it left every other slot alone. The reference is the dilated
depthwise causal conv over the state followed by the tokens, as transformers'
``Qwen4ExpTextPLELayer`` runs it, so a prefill in chunks has to agree with it at every
chunk boundary. The ``cpu`` arm runs the kernel bodies eagerly in fp32; the ``spyre`` arm
compiles them in fp16. Shapes are Qwen4-35B-A3B's PLE: 4 streams of 2048, conv width 4,
dilation 3.
"""

import pytest
import torch
import torch.nn.functional as F
from spyre_testing_plugin.pytest_plugin import spyre_available

C, K, DILATION = 4 * 2048, 4, 3
STATE = (K - 1) * DILATION
SLOTS = 9
_RTOL = {"cpu": 1e-5, "spyre": 1e-2}

DEVICES = [
    "cpu",
    pytest.param(
        "spyre", marks=pytest.mark.skipif(not spyre_available(), reason="needs a Spyre card")
    ),
]


def _rel(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.cpu().float() - expected).norm() / expected.norm()).item()


def _reference(x: torch.Tensor, state: torch.Tensor, weight: torch.Tensor):
    """transformers' short conv: ``silu(conv1d([state; x]))`` and the new state."""
    window = torch.cat([state, x], 0).t()[None]
    y = F.silu(F.conv1d(window, weight, groups=C, dilation=DILATION))
    return y[0].t(), window[0].t()[-STATE:]


class _Layer:
    """The attributes ``SpyreQwen4PLELayer``'s ``_decode`` / ``_prefill`` read, without
    building the vLLM layer (which needs a model config and weights)."""

    conv_state_len, short_conv_dilation = STATE, DILATION

    def __init__(self, weight, device, conv_cache, max_num_seqs=4):
        from spyre_inference.custom_ops.qwen_gdn_linear_attn import decode_buckets
        from spyre_inference.models import qwen4_ple as m

        cls = m.SpyreQwen4PLELayer
        for name in (
            "_consts",
            "_pad_rows",
            "_out_staging",
            "_flush_output",
            "_decode",
            "_prefill",
        ):
            setattr(self, name, getattr(cls, name).__get__(self))
        self.chunk_size = m.PREFILL_CHUNK
        self.decode_buckets = decode_buckets(max_num_seqs)
        self._spyre_consts = self._spyre_pad = self._spyre_out = None
        self.conv1d = torch.nn.Module()
        self.conv1d.weight = torch.nn.Parameter(weight)
        self.kv_cache = (_serving_state(conv_cache) if device == "spyre" else conv_cache.clone(),)


def _serving_state(conv_cache):
    """The state on device in the layout serving allocates it in, filled from the host."""
    from vllm.v1.kv_cache_interface import MambaSpec

    from spyre_inference.v1.worker.kv_cache_setup import _allocate_mamba_states

    spec = MambaSpec(shapes=(tuple(conv_cache.shape[1:]),), dtypes=(torch.float16,), block_size=1)
    torch.spyre.synchronize()
    (state,) = _allocate_mamba_states(conv_cache.shape[0], spec, torch.device("spyre"))
    state.copy_(conv_cache.half())
    return state


@pytest.fixture
def kernels(monkeypatch, device):
    """On the host the kernel bodies run eagerly: the fp32 math, without Inductor."""
    from spyre_inference.models import qwen4_ple as m

    if device == "cpu":
        monkeypatch.setattr(m, "_decode_compiled", m._decode_step)
        monkeypatch.setattr(m, "_prefill_compiled", m._prefill_chunk)


def _data(device, rows):
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(rows, C, generator=gen)
    cache = torch.randn(SLOTS, STATE, C, generator=gen)
    weight = torch.randn(C, 1, K, generator=gen) * 0.5
    if device == "spyre":
        x, cache, weight = x.half().float(), cache.half().float(), weight.half().float()
        return x, cache, weight, x.half().to("spyre")
    return x, cache, weight, x


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 3])
def test_decode_matches_the_dilated_conv(device, kernels, batch):
    """A decode batch padded to its bucket; a sequence without history starts from zeros."""
    x, cache, weight, x_in = _data(device, 8)
    slots, init = [3, 7, 1][:batch], torch.tensor([1, 0, 1][:batch])
    layer = _Layer(weight, device, cache)
    out = torch.zeros_like(x_in)
    layer._decode(x_in, slots, init, out)
    layer._flush_output(out)
    got_out, got_cache = out.cpu(), layer.kv_cache[0].cpu()
    for i, slot in enumerate(slots):
        state = cache[slot] * init[i]
        y, new_state = _reference(x[i : i + 1], state, weight)
        assert _rel(got_out[i : i + 1], y) < _RTOL[device]
        assert _rel(got_cache[slot], new_state) < _RTOL[device]
    # Slot 0 is the null block that padded rows update.
    untouched = [s for s in range(1, SLOTS) if s not in slots]
    torch.testing.assert_close(got_cache[untouched].float(), cache[untouched], atol=4e-3, rtol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tokens", [5, 64, 2 * 64 + 37])
@pytest.mark.parametrize("has_initial_state", [False, True])
def test_prefill_chunks_match_the_dilated_conv(device, kernels, tokens, has_initial_state):
    """Chunked from a state slot and back, from a non-zero row, as behind decode rows;
    fewer tokens than the state is long keeps part of the old state."""
    slot, start = 6, 3
    x, cache, weight, x_in = _data(device, start + tokens + 5)
    state = cache[slot] if has_initial_state else torch.zeros(STATE, C)
    y, new_state = _reference(x[start : start + tokens], state, weight)
    layer = _Layer(weight, device, cache)
    out = torch.zeros_like(x_in)
    layer._prefill(x_in, start, start + tokens, slot, has_initial_state, out)
    layer._flush_output(out)
    assert _rel(out.cpu()[start : start + tokens], y) < _RTOL[device]
    assert _rel(layer.kv_cache[0].cpu()[slot], new_state) < _RTOL[device]
    others = [s for s in range(1, SLOTS) if s != slot]
    torch.testing.assert_close(
        layer.kv_cache[0].cpu()[others].float(), cache[others], atol=4e-3, rtol=1e-3
    )


class _MatMul(torch.nn.Module):
    """A bias-free linear over a weight stored ``[in, out]``, as Spyre stores them."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight_t = torch.nn.Parameter(weight.t().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight_t


@pytest.mark.parametrize("device", DEVICES)
def test_gated_residual_matches_transformers(device):
    """One mix, block and combine of the hyper-connection against transformers' module,
    whose injection weight is the fused projection's last ``hc_count`` rows."""
    from transformers import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual

    from spyre_inference.models.qwen4 import SpyreGatedResidual
    from spyre_inference.models.qwen4_ple import stream_expansion

    cfg = Qwen4ExpTextConfig(hidden_size=256, hc_count=4, hc_lowrank=64, rms_norm_eps=1e-6)
    gen = torch.Generator().manual_seed(0)
    ref = Qwen4ExpTextGatedResidual(cfg)
    for param in ref.parameters():
        param.data = torch.randn(param.shape, generator=gen) * 0.1
    tokens = 32
    hidden = torch.randn(tokens, 4 * 256, generator=gen)
    block = torch.randn(tokens, 256, generator=gen)
    mixed, residual, injection = ref(hidden)
    expected_streams = residual + (block.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)

    hc = SpyreGatedResidual.__new__(SpyreGatedResidual)
    torch.nn.Module.__init__(hc)
    hc.hc_count, hc.hidden_size, hc.hc_lowrank, hc.eps, hc.use_combine = 4, 256, 64, 1e-6, True
    hc.hc_norm = torch.nn.Module()
    hc.hc_norm.weight = torch.nn.Parameter(ref.hc_norm.weight.detach().clone())
    down = torch.cat([ref.input_mix_weight_down.weight, ref.block_inject_weight.weight])
    hc.input_mix_weight_down_block_inject = _MatMul(down.detach())
    hc.input_mix_weight_up = _MatMul(ref.input_mix_weight_up.weight.detach())
    hc.register_buffer("stream_expand", stream_expansion(4, 256), persistent=False)

    def step(h, b):
        block_input, weights = hc.mix(h)
        return block_input, hc.combine(h, b, weights)

    if device == "spyre":
        hc = hc.half().to("spyre")
        got = torch.compile(step, dynamic=False, fullgraph=True)(
            hidden.half().to("spyre"), block.half().to("spyre")
        )
    else:
        got = step(hidden, block)
    tol = {"cpu": 1e-5, "spyre": 1e-2}[device]
    assert _rel(got[0], mixed.detach()) < tol
    assert _rel(got[1], expected_streams.detach()) < tol
