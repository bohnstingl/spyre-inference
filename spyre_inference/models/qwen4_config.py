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

"""``qwen4_moe`` checkpoints (Qwen4-35B-A3B) parsed as Qwen4Exp.

Transformers before 5.26 does not know ``qwen4_moe``, and vLLM before #71659 does not
know ``Qwen4MoeForConditionalGeneration``. Both name the Qwen4Exp model unchanged:
#71659 maps the architecture to ``Qwen4ExpForConditionalGeneration`` and remaps the
config to ``qwen4_exp``. This module does the same through transformers' own
registration, so the architecture resolves to Spyre's Qwen4Exp adaptation and vLLM
applies Qwen4Exp's config contract (``MODELS_CONFIG_MAP``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from transformers import AutoConfig, Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from vllm.logger import init_logger

from spyre_inference.models._prelaunch import disable_modalities

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.engine.arg_utils import EngineArgs

logger = init_logger(__name__)

QWEN4_MOE_ARCHITECTURES = {
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
}


class Qwen4MoeConfig(Qwen4ExpConfig):
    """A ``qwen4_moe`` config as a ``Qwen4ExpConfig``; its sub-configs are Qwen4Exp's.

    The text config turns the checkpoint's ``full_attention`` layer types into
    ``indexed_attention``, since the indexer fields are set.
    """

    model_type = "qwen4_moe"
    sub_configs_defaults = {
        "text_config": Qwen4ExpTextConfig,
        "vision_config": Qwen4ExpVisionConfig,
    }

    def __post_init__(self, **kwargs) -> None:
        super().__post_init__(**kwargs)
        if self.architectures:
            self.architectures = [QWEN4_MOE_ARCHITECTURES.get(a, a) for a in self.architectures]


def register_qwen4_moe_config() -> None:
    """Parse ``qwen4_moe`` as Qwen4Exp, unless transformers already knows it."""
    if "qwen4_moe" in CONFIG_MAPPING:
        return
    AutoConfig.register("qwen4_moe", Qwen4MoeConfig)


def serve_text_only(engine_args: EngineArgs, hf_config: PretrainedConfig | None) -> None:
    """Serve a Qwen4 checkpoint text only, refusing image or video input asked for in
    ``limit_mm_per_prompt``: its vision tower does not run on Spyre."""
    if engine_args.language_model_only:
        return
    if not isinstance(hf_config, Qwen4ExpConfig):
        return
    disable_modalities(engine_args, ("image", "video"), "Qwen4")
    engine_args.language_model_only = True
    logger.info("Qwen4: serving text only (language_model_only=True).")
