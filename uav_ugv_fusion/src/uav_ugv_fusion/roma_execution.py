"""Inference-only execution adapters for the pinned RoMaV2 model.

Keep model parameters and image/correspondence budgets intact. Configuration is
performed before the single receiver worker starts; no shared class is patched.
"""
from dataclasses import replace
from types import MethodType

import torch


def _intermediate_prefix(self, x, n=1):
    if self.training:
        return self._roma_original_intermediate(x, n)
    count = len(self.blocks)
    requested = tuple(range(count - n, count) if isinstance(n, int) else n)
    if not requested or len(set(requested)) != len(requested) or any(i < 0 or i >= count for i in requested):
        raise ValueError('Descriptor output layers must be unique valid block indices')
    x, (h, w) = self.prepare_tokens_with_masks(x)
    outputs = []
    for i, block in enumerate(self.blocks):
        rope = self.rope_embed(H=h, W=w) if self.rope_embed is not None else None
        x = block(x, rope)
        if i in requested:
            outputs.append(x)
        if i == max(requested):
            break
    return outputs


def configure_execution(model, *, descriptor_prefix=False, channels_last=False, compile_hidden=False):
    """Select reversible, per-model optimizations before inference starts.

    Channels-last may change floating-point reductions, so its admission uses
    end-to-end map quality against the original contiguous implementation.
    """
    descriptor = model.f
    if not hasattr(descriptor, '_roma_original_intermediate'):
        descriptor._roma_original_intermediate = descriptor._get_intermediate_layers_not_chunked
    descriptor._get_intermediate_layers_not_chunked = (
        MethodType(_intermediate_prefix, descriptor) if descriptor_prefix
        else descriptor._roma_original_intermediate)
    layout = torch.channels_last if channels_last else torch.contiguous_format
    # CuDNN follows the convolution weight layout. Refiner input is explicitly
    # converted by the upstream channels_last option before its hidden blocks.
    model.refiner_features.to(memory_format=layout)
    for refiner in model.refiners.values():
        refiner.cfg = replace(refiner.cfg, channels_last=bool(channels_last))
        refiner.to(memory_format=layout)
        hidden = refiner.hidden_blocks
        if not hasattr(hidden, '_roma_eager_forward'):
            hidden._roma_eager_forward = hidden.forward
        if compile_hidden and not hasattr(hidden, '_roma_compiled_forward'):
            hidden._roma_compiled_forward = torch.compile(
                hidden._roma_eager_forward, fullgraph=True, dynamic=False)
        hidden.forward = (hidden._roma_compiled_forward if compile_hidden
                          else hidden._roma_eager_forward)
