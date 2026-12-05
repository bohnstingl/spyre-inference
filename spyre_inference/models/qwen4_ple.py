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

"""Qwen4's per-layer embedding (PLE) on Spyre.

A PLE layer adds hashed n-gram features to every hyper-connection stream: each token's
n-gram ids index a table (20.5B parameters on Qwen4-35B-A3B), the rows are projected to
a key per stream and a shared value, the normalized streams gate the value, and a
dilated depthwise causal convolution adds local context.

* The table stays on the host and never becomes a parameter, so moving the model to
  Spyre leaves it there. ``SpyreQwen4ModelState`` hashes each step's n-grams and looks
  the rows up on the host, and the block graph gets them as ``ple_embeddings``.
* The projections, norms and gate run in the block graph.
* The convolution keeps the last ``(K - 1) * dilation`` inputs per sequence as a Mamba
  conv state, under upstream's short-conv metadata. It is an opaque op, whose body runs
  two compiled kernels that read and write the state slots in-graph: one per decode
  batch, padded to a power of two, and one per prefill chunk.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen4ExpTextConfig
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpNGramEmbedding
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLEGroupedNorm, Qwen4ExpPLELayer
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from spyre_inference.custom_ops.qwen_gdn_linear_attn import decode_buckets
from spyre_inference.custom_ops.utils import convert
from spyre_inference.v1.worker import compile_guard

PREFILL_CHUNK = 64


def grouped_gemma_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, groups: int, eps: float
) -> torch.Tensor:
    """GemmaRMSNorm over each of ``groups`` equal slices of the last dim of ``[T, G * H]``,
    in the activation dtype."""
    tokens, width = x.shape
    size = width // groups
    normed = F.rms_norm(x.reshape(tokens * groups, size), (size,), eps=eps)
    return normed.reshape(tokens, width) * (1.0 + weight)


def stream_expansion(streams: int, size: int, dtype: torch.dtype | None = None) -> torch.Tensor:
    """One-hot ``[streams, streams * size]``: ``w @ E`` repeats each stream's scalar over
    its ``size`` lanes, ``x @ E.t()`` sums each stream's lanes.

    A matmul, because a per-stream scalar broadcast over a ``[T, streams, 1]`` view
    does not lower at a few tokens (stick incompatibility), and a mid-stick column
    slice of ``[T, streams]`` does not lower at all.
    """
    expand = torch.zeros(streams, streams * size, dtype=dtype)
    for stream in range(streams):
        expand[stream, stream * size : (stream + 1) * size] = 1
    return expand


def _decode_step(
    x: torch.Tensor,
    pad: torch.Tensor,
    row_ids: torch.Tensor,
    out: torch.Tensor,
    conv_cache: torch.Tensor,
    slots: torch.Tensor,
    init: torch.Tensor,
    window_w: torch.Tensor,
) -> None:
    """One token for each of ``B`` sequences: conv-state shift, dilated conv, SiLU.

    Rows ``row_ids`` [B] of ``cat(x, pad)`` are the step's inputs, written to the same
    rows of ``out`` [T + 1, C], whose last row takes the padded ones; conv_cache
    [S, W - 1, C], slots / init [B] (0 starts from a zero state), window_w [W, C]: the
    kernel over the whole window, zero between its dilated taps.
    """
    rows = torch.cat([x, pad], 0).index_select(0, row_ids)
    state = conv_cache[slots] * init[:, None, None]
    window = torch.cat([state, rows.unsqueeze(1)], 1)
    conv_cache[slots] = window[:, 1:]
    out[row_ids] = F.silu((window * window_w).sum(1))


def _prefill_chunk(
    x: torch.Tensor,
    pad: torch.Tensor,
    row_ids: torch.Tensor,
    out_ids: torch.Tensor,
    out: torch.Tensor,
    conv_cache: torch.Tensor,
    slot: torch.Tensor,
    init: torch.Tensor,
    state_rows: torch.Tensor,
    taps: torch.Tensor,
    dilation: int,
) -> None:
    """One chunk of ``L`` tokens of one sequence, from and back to its state slot.

    Rows ``row_ids`` [L] of ``cat(x, pad)`` are the chunk's tokens, padded with zero rows
    after the real ones, and are written to rows ``out_ids`` of ``out`` [T + 1, C], whose
    last row takes the padded ones; slot / init [1], state_rows [W - 1] (rows of the
    window that become the conv state), taps [K, C].
    """
    rows = torch.cat([x, pad], 0).index_select(0, row_ids)
    length = rows.shape[0]
    window = torch.cat([conv_cache[slot][0] * init, rows], 0)
    acc = window[0:length] * taps[0]
    for tap in range(1, taps.shape[0]):
        acc = acc + window[tap * dilation : tap * dilation + length] * taps[tap]
    conv_cache[slot] = window.index_select(0, state_rows).unsqueeze(0)
    out[out_ids] = F.silu(acc)


_decode_compiled = torch.compile(_decode_step, dynamic=False)
_prefill_compiled = torch.compile(_prefill_chunk, dynamic=False)
compile_guard.watch(_decode_step, "Qwen4 PLE conv decode kernel")
compile_guard.watch(_prefill_chunk, "Qwen4 PLE conv prefill chunk kernel")


def spyre_qwen4_ple_conv(x: torch.Tensor, out: torch.Tensor, layer_name: LayerNameType) -> None:
    forward_context: ForwardContext = get_forward_context()
    layer = forward_context.no_compile_layers[_resolve_layer_name(layer_name)]
    layer.short_conv(x, out)


def spyre_qwen4_ple_conv_fake(
    x: torch.Tensor, out: torch.Tensor, layer_name: LayerNameType
) -> None:
    return None


direct_register_custom_op(
    op_name="spyre_qwen4_ple_conv",
    op_func=spyre_qwen4_ple_conv,
    mutates_args=["out"],
    fake_impl=spyre_qwen4_ple_conv_fake,
)


class SpyreQwen4NGramEmbedding(Qwen4ExpNGramEmbedding):
    """Upstream's n-gram hashing over a table on the host.

    Holds no parameters or buffers: the table and the hash constants are host tensors
    the model state reads, so ``model.to(spyre)`` leaves them where they are.
    """

    def __init__(
        self, config: Qwen4ExpTextConfig, embedding_dim: int, ple_dense_layer_id: int
    ) -> None:
        nn.Module.__init__(self)
        self.ple_dense_layer_id = ple_dense_layer_id
        self.embedding_dim = embedding_dim
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.ngram_size < 2 or embedding_dim % self.ngram_heads:
            raise ValueError(
                f"PLE needs ngram_size >= 2 and ple_embed_dim divisible by the "
                f"{self.ngram_heads} n-gram heads; got {self.ngram_size}, {embedding_dim}."
            )
        self.head_dim = embedding_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.unigram_vocab_size = int(config.vocab_size)
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 512))
        self.layer_multipliers = torch.tensor(
            self._make_layer_multipliers(
                ngram_size=self.ngram_size,
                unigram_vocab_size=self.unigram_vocab_size,
                seed=int(getattr(config, "seed", 1234)),
                ple_dense_layer_id=ple_dense_layer_id,
            ),
            dtype=torch.long,
        )
        sizes, offsets, total = self._make_vocab_layout(
            ngram_vocab_size_base=int(config.ngram_vocab_size_base),
            ngram_heads=self.ngram_heads,
            ple_dense_layer_id=ple_dense_layer_id,
        )
        self.ngram_heads_vocab_sizes = torch.tensor(sizes, dtype=torch.long)
        self.ngram_heads_offsets = torch.tensor(offsets, dtype=torch.long)
        self.num_rows = round_up(total, int(config.make_ngram_vocab_size_divisible_by))
        # The checkpoint's dtype: rows are cast when looked up. Zeros stay unbacked until
        # written, so a dummy load costs no host memory.
        self.table = torch.zeros(self.num_rows, self.head_dim, dtype=torch.bfloat16)
        # Upstream's model state skips n-gram modules whose table is not disk-offloaded.
        self.ngram_embedding = None

    def lookup(self, ngram_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """``[T, ngram_heads]`` ids to their concatenated rows ``[T, embedding_dim]``."""
        return F.embedding(ngram_ids, self.table).to(dtype).flatten(-2)

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("Spyre PLE rows are looked up by the model state, on the host.")

    def start_prefetch(self, *args: Any, **kwargs: Any) -> None:
        return None

    def load_weights(self, weights) -> set[str]:
        constants = {
            "layer_multipliers": self.layer_multipliers,
            "ngram_heads_offsets": self.ngram_heads_offsets,
            "ngram_heads_vocab_sizes": self.ngram_heads_vocab_sizes,
        }
        prefix = "ngram_embedding.shard_"
        shard_rows = -(-self.num_rows // self.split_ngram_parts)
        loaded: set[str] = set()
        for name, weight in weights:
            if name in constants:
                if not torch.equal(weight.to(torch.long), constants[name]):
                    raise ValueError(f"PLE {name} in the checkpoint differs from its hash.")
                continue
            index, _, suffix = name.removeprefix(prefix).partition(".")
            if not name.startswith(prefix) or suffix != "weight" or not index.isdigit():
                raise ValueError(f"Unexpected PLE embedding weight {name!r}.")
            start = int(index) * shard_rows
            if weight.shape != (min(shard_rows, self.num_rows - start), self.head_dim):
                raise ValueError(f"PLE shard {index} has shape {tuple(weight.shape)}.")
            self.table[start : start + weight.shape[0]].copy_(weight)
            loaded.add(name)
        return loaded


class SpyreQwen4PLELayer(Qwen4ExpPLELayer):
    """Upstream's ``Qwen4ExpPLELayer`` (same weights, state and cache spec) on Spyre."""

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        vllm_config: VllmConfig,
        layer_idx: int,
        ple_dense_layer_id: int,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        model_config = vllm_config.model_config
        self.use_sequence_parallel = False
        self.model_config = model_config
        self.cache_config = vllm_config.cache_config
        self.layer_idx = layer_idx
        self.ple_dense_layer_id = ple_dense_layer_id
        self.prefix = prefix
        self.hidden_size = int(config.hidden_size)
        self.hc_count = int(config.hc_count)
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.conv_kernel_size = int(config.ple_conv_kernel_size)
        self.short_conv_dilation = int(config.ngram_size)
        self.conv_state_len = (self.conv_kernel_size - 1) * self.short_conv_dilation
        self.num_spec_tokens = vllm_config.num_speculative_tokens
        if self.num_spec_tokens:
            raise NotImplementedError("Spyre Qwen4 PLE does not support speculative decoding.")
        self.activation = "silu"
        self.eps = float(config.rms_norm_eps)
        self.ple_embedding = SpyreQwen4NGramEmbedding(
            config, int(config.ple_embed_dim), ple_dense_layer_id
        )
        self.kv_proj = MergedColumnParallelLinear(
            int(config.ple_embed_dim),
            [self.hc_hidden_size, self.hidden_size],
            bias=False,
            params_dtype=model_config.dtype,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.kv_proj",
            disable_tp=True,
        )
        norm_args = (self.hc_hidden_size, self.eps, self.hidden_size, model_config.dtype)
        self.norm_key = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.norm_query = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.norm_conv = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.conv1d = nn.Conv1d(
            self.hc_hidden_size,
            self.hc_hidden_size,
            self.conv_kernel_size,
            groups=self.hc_hidden_size,
            padding=self.conv_state_len,
            dilation=self.short_conv_dilation,
            bias=False,
            dtype=model_config.dtype,
        )
        expand = stream_expansion(self.hc_count, self.hidden_size, model_config.dtype)
        self.register_buffer("stream_expand", expand, persistent=False)
        self.register_buffer("stream_sum", expand.t().contiguous(), persistent=False)
        self.kv_cache = (torch.tensor([]),)
        self.chunk_size = PREFILL_CHUNK
        self.decode_buckets = decode_buckets(vllm_config.scheduler_config.max_num_seqs)
        self._spyre_consts: dict[str, torch.Tensor] | None = None
        self._spyre_pad: torch.Tensor | None = None
        self._spyre_out: torch.Tensor | None = None
        static_ctx = get_current_vllm_config().compilation_config.static_forward_context
        if prefix in static_ctx:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_ctx[prefix] = self

    def bind_kv_cache(self, kv_cache: Any) -> None:
        # Spyre allocates each state as its own tensor (kv_cache_setup).
        if isinstance(kv_cache, tuple):
            self.kv_cache = tuple(kv_cache)
            return
        MambaBase.bind_kv_cache(self, kv_cache)

    def forward(self, hidden_states: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        """``hidden_states`` [T, hc * H] plus the PLE update; ``embeddings`` [T, ple_dim]."""
        kv, _ = self.kv_proj(embeddings)
        key, value = kv.split([self.hc_hidden_size, self.hidden_size], -1)
        groups = self.hc_count
        key = grouped_gemma_rms_norm(key, self.norm_key.weight, groups, self.eps)
        query = grouped_gemma_rms_norm(hidden_states, self.norm_query.weight, groups, self.eps)
        # Per stream [T, hc]: the scaled key . query, then sign(g) sqrt(|g|), with |g|
        # floored at 1e-6 as upstream does.
        gate = ((key * query) @ self.stream_sum) * self.hidden_size**-0.5
        gate = gate * torch.rsqrt(gate.abs().clamp_min(1e-6))
        gated = (torch.sigmoid(gate) @ self.stream_expand) * torch.cat([value] * groups, -1)
        conv_in = grouped_gemma_rms_norm(gated, self.norm_conv.weight, groups, self.eps)
        conv_out = torch.zeros_like(conv_in)
        torch.ops.vllm.spyre_qwen4_ple_conv(conv_in, conv_out, _encode_layer_name(self.prefix))
        return hidden_states + gated + conv_out

    def short_conv(self, x: torch.Tensor, out: torch.Tensor) -> None:
        attn_metadata = get_forward_context().attn_metadata
        if isinstance(attn_metadata, dict):
            attn_metadata = attn_metadata.get(self.prefix)
        if attn_metadata is None:
            # Profile and dummy runs: no state to read or write.
            return
        assert isinstance(attn_metadata, PleShortConvAttentionMetadata)
        assert attn_metadata.spec_sequence_masks is None
        assert not is_conv_state_dim_first(), "Spyre PLE needs the SD conv state layout."
        assert attn_metadata.query_start_loc is not None
        assert attn_metadata.state_indices_tensor is not None
        num_decodes = attn_metadata.num_decodes
        qsl = attn_metadata.query_start_loc.cpu().tolist()
        slots = attn_metadata.state_indices_tensor.cpu().tolist()
        if num_decodes > 0:
            assert attn_metadata.has_initial_states_d is not None
            init = attn_metadata.has_initial_states_d.cpu()[:num_decodes]
            self._decode(x, slots[:num_decodes], init, out)
        if attn_metadata.num_prefills > 0:
            assert attn_metadata.has_initial_states_p is not None
            has_init = attn_metadata.has_initial_states_p.cpu().tolist()
            for i in range(attn_metadata.num_prefills):
                request = num_decodes + i
                self._prefill(x, qsl[request], qsl[request + 1], slots[request], has_init[i], out)
        self._flush_output(out)

    def _consts(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        if self._spyre_consts is None:
            # conv1d.weight is [C, 1, K]; tap k reads the input k * dilation rows later.
            taps = self.conv1d.weight.detach().to("cpu", torch.float32)[:, 0, :].t()
            window = torch.zeros(self.conv_state_len + 1, taps.shape[1])
            window[:: self.short_conv_dilation] = taps
            self._spyre_consts = {
                "taps": convert(taps.contiguous().to(dtype), device=device),
                "window": convert(window.to(dtype), device=device),
            }
        return self._spyre_consts

    def _pad_rows(self, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Zero rows gathered next to the step's rows, so the kernels compile once per
        bucket and never copy a row range of their input."""
        if self._spyre_pad is None or self._spyre_pad.shape[1] != width:
            self._spyre_pad = convert(
                torch.zeros(self.chunk_size, width, dtype=dtype), device=device
            )
        return self._spyre_pad

    def _out_staging(self, x: torch.Tensor) -> torch.Tensor:
        """``[T + 1, C]``: the kernels write their rows here in-graph, padded rows to the
        last one; copied whole into the op's output once per step."""
        rows = x.shape[0] + 1
        if self._spyre_out is None or self._spyre_out.shape[0] != rows:
            self._spyre_out = torch.zeros(rows, x.shape[1], dtype=x.dtype, device=x.device)
        return self._spyre_out

    def _flush_output(self, output: torch.Tensor) -> None:
        if self._spyre_out is not None and self._spyre_out.shape[0] == output.shape[0] + 1:
            output.copy_(self._spyre_out[: output.shape[0]])

    def _decode(self, x: torch.Tensor, slots: list[int], init: torch.Tensor, out) -> None:
        """The first ``len(slots)`` rows of ``x`` are one decode token each."""
        bs = len(slots)
        padded = next(b for b in self.decode_buckets if b >= bs)
        device, dtype = x.device, x.dtype
        total = x.shape[0]
        # Padded rows read the first pad row, write the scratch output row and update
        # the null block, which no request reads.
        row_ids = torch.cat([torch.arange(bs), torch.full((padded - bs,), total)])
        host_slots = torch.full((padded,), NULL_BLOCK_ID, dtype=torch.int64)
        host_slots[:bs] = torch.tensor(slots, dtype=torch.int64)
        host_init = torch.zeros(padded, dtype=dtype)
        host_init[:bs] = init.to(dtype)
        _decode_compiled(
            x,
            self._pad_rows(x.shape[1], device, dtype),
            convert(row_ids, device=device),
            self._out_staging(x),
            self.kv_cache[0],
            convert(host_slots, device=device),
            convert(host_init, device=device),
            self._consts(device, dtype)["window"],
        )

    def _prefill(self, x: torch.Tensor, start: int, end: int, slot: int, has_init: bool, out):
        device, dtype = x.device, x.dtype
        total, chunk = x.shape[0], self.chunk_size
        slot_dev = convert(torch.tensor([slot], dtype=torch.int64), device=device)
        for offset in range(start, end, chunk):
            n = min(chunk, end - offset)
            real = torch.arange(offset, offset + n)
            row_ids = torch.cat([real, total + torch.arange(n, chunk)])
            out_ids = torch.cat([real, torch.full((chunk - n,), total)])
            init = 1.0 if has_init or offset > start else 0.0
            _prefill_compiled(
                x,
                self._pad_rows(x.shape[1], device, dtype),
                convert(row_ids, device=device),
                convert(out_ids, device=device),
                self._out_staging(x),
                self.kv_cache[0],
                slot_dev,
                convert(torch.tensor([init], dtype=dtype), device=device),
                convert(torch.arange(n, n + self.conv_state_len), device=device),
                self._consts(device, dtype)["taps"],
                self.short_conv_dilation,
            )

    def warm_kernels(self, body_buckets: list[int]) -> None:
        """Compile the kernels at every shape serving can present, on the null block."""
        device, dtype = self.kv_cache[0].device, self.kv_cache[0].dtype
        for tokens in body_buckets:
            # From a device op, like serving: the kernels guard on the input's layout.
            x = convert(torch.zeros(tokens, self.hc_hidden_size, dtype=dtype), device=device) + 0
            out = torch.empty_like(x)
            for bs in self.decode_buckets:
                if bs <= tokens:
                    self._decode(x, [NULL_BLOCK_ID] * bs, torch.zeros(bs), out)
            self._prefill(x, 0, min(tokens, self.chunk_size), NULL_BLOCK_ID, False, out)
            self._flush_output(out)
