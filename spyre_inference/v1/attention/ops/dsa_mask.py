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

"""DSA top-k token selection as an additive mask stack. See ``spyre_inference.v1.attention.dsa``."""

import torch

from spyre_inference.v1.attention.ops.topk_threshold import MASKED, topk_threshold


def dsa_mask_kernel(
    *,
    index_q,
    index_w,
    query_row_index,
    k_pages,
    page_index_table,
    mask_stack,
    num_blocks,
    key_offset,
    index_heads,
    index_topk,
    steps,
):
    """One sequence's mask stack with everything outside its top ``index_topk`` masked.

    The lightning-indexer score of query ``t`` and cached token ``j`` is
    ``sum_h w[t, h] * relu(q[t, h] . k[j])``, ``k`` being columns
    ``key_offset : key_offset + index_head_dim`` of the latent row.

    Expected shapes:
        index_q: [rows, index_heads, index_head_dim], softmax scale folded in
        index_w: [rows, >= index_heads], head weights (zero past index_heads)
        query_row_index: [padded_query_len] int32, this sequence's absolute rows
        k_pages: [num_pages_total, 1, block_size, head_size], the latent cache
        page_index_table, mask_stack: the paged walk's, [num_blocks, ...] on dim 0
    """
    from torch_spyre._inductor.wsr import for_each_tile

    dtype = mask_stack.dtype
    head_size = k_pages.shape[-1]
    index_head_dim = index_q.shape[-1]
    floor = torch.finfo(dtype).min
    # Zero outside the indexer key, so the whole latent row is the matmul operand: an
    # in-graph slice of the gathered page does not lower.
    q = index_q.index_select(0, query_row_index)
    q = torch.nn.functional.pad(q, (key_offset, head_size - key_offset - index_head_dim))
    w = index_w.index_select(0, query_row_index)[:, :index_heads]

    # Every tensor a body reads is an operand: an op on a captured one lands in the loop's
    # kernel without belonging to the loop, which the loop scheduler refuses.
    def score_body(_, tiles):
        page_index, base, k_pages, q, w = tiles
        page = k_pages.index_select(0, page_index[0, 0:1]).squeeze(0).squeeze(0)
        scores = torch.bmm(w.unsqueeze(1), torch.relu(torch.matmul(q, page.t()))).squeeze(1)
        visible = (base[0] > -MASKED / 2).to(dtype)
        return None, (scores * visible + (visible - 1.0) * MASKED).unsqueeze(0)

    _, scores = for_each_tile(
        score_body,
        (page_index_table[:num_blocks], mask_stack[:num_blocks], k_pages, q, w),
        dims=(0, 0, None, None, None),
        tile_size=1,
        out_dim=0,
    )
    threshold = topk_threshold(scores, index_topk, steps)

    def mask_body(_, tiles):
        scores, base, threshold = tiles
        keep = (scores >= threshold.unsqueeze(0)).to(dtype)
        # Arithmetic rather than torch.where, whose fused select does not lower here.
        return None, (base + (keep - 1.0) * -floor).clamp(min=floor)

    _, mask = for_each_tile(
        mask_body,
        (scores, mask_stack[:num_blocks], threshold),
        dims=(0, 0, None),
        tile_size=1,
        out_dim=0,
    )
    return mask
