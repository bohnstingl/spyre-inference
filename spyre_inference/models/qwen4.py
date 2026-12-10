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

"""Qwen4 (``vllm.models.qwen4_exp``, e.g. Qwen4-35B-A3B) on Spyre, text only.

Upstream's NVIDIA model runs its hyper-connections, PLE and QSA only through Triton and
CUDA kernels, and QSA requires BF16. These classes build the same model under the same
weight names from Spyre pieces:

* GatedDeltaNet layers: upstream's ``QwenGatedDeltaNetAttention``, whose Spyre OOT
  class is ``custom_ops.qwen_gdn_linear_attn``;
* indexed-attention layers: ``SpyreQsaAttention``;
* MoE: upstream's block, its routed experts on the Spyre MoE recipe;
* hyper-connections: ``SpyreGatedResidual``, in PyTorch;
* PLE: ``SpyreQwen4PLELayer``, its n-gram table on the host.

Each decoder layer applies its own hyper-connection combines, as transformers does,
rather than deferring the last one to the next layer, so a block graph returns one
tensor.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen4ExpTextConfig
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.model_executor.models.utils import (
    StageMissingLayer,
    extract_layer_index,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.models.qwen4_exp.common.hyperconnection import GroupedGemmaRMSNorm
from vllm.models.qwen4_exp.nvidia import model as qwen4_model
from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from spyre_inference.custom_ops.rms_norm import rms_norms_in_activation_dtype
from spyre_inference.custom_ops.utils import convert
from spyre_inference.models.qwen4_ple import (
    SpyreQwen4NGramEmbedding,
    SpyreQwen4PLELayer,
    grouped_gemma_rms_norm,
    stream_expansion,
)
from spyre_inference.moe import SpyreMoERecipe, configure_spyre_moe_layer
from spyre_inference.v1.attention.qsa import SpyreQsaAttention
from spyre_inference.v1.worker import compile_guard

logger = init_logger(__name__)

# Softmax over all experts, top-k, renormalized (norm_topk_prob) is a softmax over the
# top-k logits, which topk_softmax computes without the 256-way softmax.
QWEN4_MOE_RECIPE = SpyreMoERecipe(
    activation="silu",
    routing="topk_softmax",
    # Four experts per trip of the all-expert loop for 128-512-token batches, as gemma-4.
    expert_group=4,
    expert_group_tokens=(128, 512),
)


class SpyreGatedResidual(nn.Module):
    """Qwen4's gated hyper-connection over ``hc_count`` residual streams.

    ``mix`` normalizes each stream, gates them through a low-rank projection and averages
    them into the block input; ``combine`` adds the block output back to each stream,
    weighted per stream. Weights as upstream's: ``hc_norm``, the down projection fused
    with the injection one (``input_mix_weight_down_block_inject``), and the up
    projection; a final mixer (``use_combine=False``) has a plain down projection.
    """

    def __init__(
        self, config: Qwen4ExpTextConfig, *, use_combine: bool = True, prefix: str = ""
    ) -> None:
        super().__init__()
        self.hc_count = int(config.hc_count)
        self.hidden_size = int(config.hidden_size)
        self.hc_lowrank = int(config.hc_lowrank)
        self.eps = float(config.rms_norm_eps)
        self.use_combine = use_combine
        hyper = self.hc_count * self.hidden_size
        self.hc_norm = GroupedGemmaRMSNorm(
            hyper, eps=self.eps, group_size=self.hidden_size, dtype=None
        )
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                hyper,
                [self.hc_lowrank, self.hc_count],
                bias=False,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                hyper,
                self.hc_lowrank,
                bias=False,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            hyper,
            bias=False,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )
        if use_combine:
            self.register_buffer(
                "stream_expand",
                stream_expansion(self.hc_count, self.hidden_size, torch.get_default_dtype()),
                persistent=False,
            )

    def mix(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``[T, hc * H]`` streams to the block input ``[T, H]`` and, with a combine, the
        per-stream injection weights ``[T, hc]``.

        Streams are column ranges of the 2-D state throughout: a ``[T, hc, H]`` view
        times a ``[T, hc, 1]`` weight does not lower at a few tokens.
        """
        normed = grouped_gemma_rms_norm(hidden_states, self.hc_norm.weight, self.hc_count, self.eps)
        if self.use_combine:
            down = self.input_mix_weight_down_block_inject(normed)
            lowrank, injection = down.split([self.hc_lowrank, self.hc_count], -1)
            injection = 2.0 * torch.sigmoid(injection / self.hc_count)
        else:
            lowrank, injection = self.input_mix_weight_down(normed), None
        gated = torch.sigmoid(self.input_mix_weight_up(F.silu(lowrank / self.hc_count))) * normed
        size = self.hidden_size
        mixed = gated[:, :size]
        for stream in range(1, self.hc_count):
            mixed = mixed + gated[:, stream * size : (stream + 1) * size]
        return mixed * (1.0 / self.hc_count), injection

    def combine(
        self, hidden_states: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor
    ) -> torch.Tensor:
        weights = injection @ self.stream_expand
        return hidden_states + torch.cat([block_output] * self.hc_count, -1) * weights


def _expand_streams(embeds: torch.Tensor, hc_count: int) -> torch.Tensor:
    return embeds.repeat(1, hc_count)


def _final_mix(mixer: SpyreGatedResidual, hidden_states: torch.Tensor) -> torch.Tensor:
    return mixer.mix(hidden_states)[0]


# Outside the per-block graphs, so compiled here: neither has an eager Spyre kernel.
_expand_streams_compiled = torch.compile(_expand_streams, dynamic=False, fullgraph=True)
_final_mix_compiled = torch.compile(_final_mix, dynamic=False, fullgraph=True)
compile_guard.watch(_expand_streams, "Qwen4 hyper-connection stream expansion")
compile_guard.watch(_final_mix, "Qwen4 final hyper-connection mixer")


class SpyreQwen4ExpDecoderLayer(qwen4_model.Qwen4ExpDecoderLayer):
    """Upstream's decoder layer, built from the Spyre pieces."""

    def __init__(self, vllm_config: VllmConfig, layer_type: str, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)
        self.use_hc_sequence_parallel = False
        self.use_sequence_parallel = False
        self.ple: SpyreQwen4PLELayer | None = None
        if self.layer_idx + 1 in config.ple_layer_ids:
            self.ple = SpyreQwen4PLELayer(
                config,
                vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=sorted(set(config.ple_layer_ids)).index(self.layer_idx + 1),
                prefix=f"{prefix}.ple",
            )
        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
            )
        elif layer_type not in qwen4_model._QSA_LAYER_TYPES:
            raise ValueError(f"Invalid layer_type {layer_type}")
        elif getattr(config, "indexer_n_heads", None) is not None:
            self.self_attn = SpyreQsaAttention(
                vllm_config=vllm_config,
                config=config,
                layer_id=self.layer_idx,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )
        else:
            # Without an indexer the layer is Qwen3-Next's full attention; its per-head
            # q/k norms run in the activation dtype, as SpyreQsaAttention's do.
            with rms_norms_in_activation_dtype():
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=vllm_config.model_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                )
        self.mlp = qwen4_model.Qwen4ExpSparseMoeBlock(
            vllm_config=vllm_config, prefix=f"{prefix}.mlp"
        )
        configure_spyre_moe_layer(self.mlp.experts.routed_experts, QWEN4_MOE_RECIPE)
        self.attn_hyper_connection = SpyreGatedResidual(
            config, prefix=maybe_prefix(prefix, "attn_hyper_connection")
        )
        self.mlp_hyper_connection = SpyreGatedResidual(
            config, prefix=maybe_prefix(prefix, "mlp_hyper_connection")
        )

    def forward(  # ty: ignore[invalid-method-override]
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        ple_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.ple is not None:
            if ple_embeddings is None:
                raise RuntimeError("Qwen4 PLE layer without ple_embeddings.")
            ple_rows = ple_embeddings[:, self.ple.ple_dense_layer_id]
            hidden_states = self.ple(hidden_states, ple_rows)
        block_input, injection = self.attn_hyper_connection.mix(hidden_states)
        if self.layer_type == "linear_attention":
            block_output = self.linear_attn(hidden_states=block_input)
        else:
            block_output = self.self_attn(hidden_states=block_input, positions=positions)
        assert injection is not None
        hidden_states = self.attn_hyper_connection.combine(hidden_states, block_output, injection)
        block_input, injection = self.mlp_hyper_connection.mix(hidden_states)
        assert injection is not None
        return self.mlp_hyper_connection.combine(hidden_states, self.mlp(block_input), injection)


class SpyreQwen4ExpModel(qwen4_model.Qwen4ExpModel):
    """Upstream's text model on Spyre: no sequence or pipeline parallelism, no MTP."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        if get_pp_group().world_size > 1:
            raise NotImplementedError("Qwen4 on Spyre does not support pipeline parallelism.")
        if vllm_config.speculative_config is not None:
            raise NotImplementedError("Qwen4 on Spyre does not support speculative decoding.")
        self.config = config
        self.num_redundant_experts = 0
        self.use_hc_sequence_parallel = False
        self.use_sequence_parallel = False
        self.vocab_size = config.vocab_size
        self._qsa_layer_ids = frozenset(
            index
            for index, layer_type in enumerate(config.layer_types)
            if layer_type in qwen4_model._QSA_LAYER_TYPES
            and getattr(config, "indexer_n_heads", None) is not None
        )
        self.topk_indices_buffer = None
        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, config.hidden_size)
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: SpyreQwen4ExpDecoderLayer(
                vllm_config, config.layer_types[extract_layer_index(prefix)], prefix
            ),
            prefix=f"{prefix}.layers",
        )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self, qwen4_model.Qwen4ExpSparseMoeBlock, enable_eplb=False
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size * config.hc_count
        )
        self.hyper_connection_mixer = SpyreGatedResidual(
            config, use_combine=False, prefix=maybe_prefix(prefix, "hyper_connection_mixer")
        )
        self._mtp_hidden_buffer = None

    def forward(  # ty: ignore[invalid-method-override]
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        ple_embeddings: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds is required")
            inputs_embeds = self.embed_input_ids(input_ids)
        hidden_states = _expand_streams_compiled(inputs_embeds, self.config.hc_count)
        for layer in self.layers[self.start_layer : self.end_layer]:
            hidden_states = layer(hidden_states, positions, ple_embeddings)
        return _final_mix_compiled(self.hyper_connection_mixer, hidden_states)


def _forward_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {"ple_embeddings": kwargs.get("ple_embeddings")}


class SpyreQwen4ExpForCausalLM(qwen4_model.Qwen4ExpForCausalLM):
    """``Qwen4ExpForCausalLM`` on ``SpyreQwen4ExpModel``."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        self.model = SpyreQwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, prefix=maybe_prefix(prefix, "lm_head")
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        self.set_moe_parameters(self.model.layers)

    @staticmethod
    def get_model_state_cls():
        return SpyreQwen4ModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        return self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds, **_forward_kwargs(kwargs)
        )


class SpyreQwen4ExpForConditionalGeneration(qwen4_model.Qwen4ExpForConditionalGeneration):
    """``Qwen4ExpForConditionalGeneration``, text only, on ``SpyreQwen4ExpForCausalLM``."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None or not multimodal_config.language_model_only:
            raise NotImplementedError(
                "Qwen4 on Spyre serves text only: its vision tower does not run on Spyre. "
                "Pass language_model_only=True."
            )
        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = True
        self.use_data_parallel = False
        self.is_multimodal_pruning_enabled = False
        self.video_pruning_method = None
        self.video_pruning_rate = 0.0
        self._tokenizer = None
        self.visual = StageMissingLayer("vision_tower")
        self._tower_model_names = []
        self.use_deepstack = False
        self.deepstack_num_level = 0
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = 0
        with self._mark_language_model(vllm_config):
            self.language_model = SpyreQwen4ExpForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors
        self.set_moe_parameters(self.language_model.model.layers)

    @staticmethod
    def get_model_state_cls():
        return SpyreQwen4ModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        return self.language_model.model(
            input_ids, positions, intermediate_tensors, inputs_embeds, **_forward_kwargs(kwargs)
        )


class SpyreQwen4ModelState(Qwen4ExpModelState):
    """Upstream's Qwen4 state, with each step's PLE rows looked up on the host.

    Upstream hands the model ``query_start_loc`` and ``ngram_context`` and hashes the
    n-grams in the block. Here the same hash runs on the host, over the same inputs, and
    the model gets the rows on the card: ``ple_embeddings`` ``[T, PLE layers,
    ple_embed_dim]``. The Spyre mixin, first in the MRO, sets ``spyre_device``.
    """

    def __init__(self, vllm_config: VllmConfig, model: nn.Module, encoder_cache, device) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        tables = [m for m in model.modules() if isinstance(m, SpyreQwen4NGramEmbedding)]
        self.ple_tables = sorted(tables, key=lambda m: m.ple_dense_layer_id)
        self.ple_dtype = vllm_config.model_config.dtype

    def _ple_embeddings(
        self, input_ids: torch.Tensor, query_start_loc: torch.Tensor, ngram_context: torch.Tensor
    ) -> torch.Tensor:
        rows = [
            table.lookup(
                table.compute_ngram_ids(input_ids, query_start_loc, ngram_context), self.ple_dtype
            )
            for table in self.ple_tables
        ]
        return convert(torch.stack(rows, 1), device=self.spyre_device)

    def prepare_inputs(self, input_batch, req_states) -> dict[str, Any]:
        model_inputs = MambaHybridModelState.prepare_inputs(self, input_batch, req_states)
        if not self.ple_tables:
            return model_inputs
        padded_reqs = input_batch.num_reqs_after_padding
        query_start_loc = self.ple_query_start_loc
        query_start_loc[: padded_reqs + 1].copy_(input_batch.query_start_loc)
        # Unused capacity as trailing zero-length requests, as upstream does.
        query_start_loc[padded_reqs + 1 :].copy_(input_batch.query_start_loc[-1])
        ngram_context = self._prepare_ngram_context(input_batch, req_states)
        model_inputs["ple_embeddings"] = self._ple_embeddings(
            input_batch.input_ids, query_start_loc, ngram_context
        )
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = MambaHybridModelState.prepare_dummy_inputs(self, num_reqs, num_tokens)
        if self.ple_tables:
            width = self.ple_tables[0].embedding_dim
            rows = torch.zeros(num_tokens, len(self.ple_tables), width, dtype=self.ple_dtype)
            model_inputs["ple_embeddings"] = convert(rows, device=self.spyre_device)
        return model_inputs
