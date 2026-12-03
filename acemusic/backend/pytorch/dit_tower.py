"""Run the Flash text and diffusion towers with Transformers' Qwen3.5 layers."""

from importlib.util import find_spec
import inspect

import torch
from torch import nn
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen


def _implementation(function):
    """The function a Transformers hub-kernel wrapper actually calls."""
    try:
        nonlocals = inspect.getclosurevars(function).nonlocals
    except TypeError:
        return function
    return nonlocals.get("implementation", function)


def kernel_name(function):
    """Name the kernel that runs, e.g. `fla.ops...chunk_gated_delta_rule`, not the wrapper."""
    implementation = _implementation(function)
    return f"{implementation.__module__}.{implementation.__name__}"


def load_kernels(device):
    """Use the upstream GDN kernels for the requested execution device."""
    if device.type == "cuda":
        return qwen.causal_conv1d_fn, getattr(qwen, "chunk_gated_delta_rule", None) or qwen.torch_chunk_gated_delta_rule
    return None, qwen.torch_chunk_gated_delta_rule


class Tower(nn.Module):
    """Load the checkpoint into Qwen3.5 decoder layers and apply the trained audio directions."""

    def __init__(self, spec, state, norm, device, *, bidirectional, kernels):
        super().__init__()
        # FlashAttention 2 is used when installed; PyTorch SDPA serves devices without it.
        attention = "flash_attention_2" if device.type == "cuda" and find_spec("flash_attn") else "sdpa"
        config = Qwen3_5TextConfig.from_dict(dict(spec), attn_implementation=attention)
        self.bidirectional = bidirectional
        with torch.device("meta"):
            self.layers = nn.ModuleList(
                qwen.Qwen3_5DecoderLayer(config, index) for index in range(config.num_hidden_layers)
            )
            self.norm = qwen.Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
            for layer in self.layers:
                if hasattr(layer, "self_attn"):
                    layer.self_attn.is_causal = not bidirectional
                else:
                    gdn = layer.linear_attn
                    # Older Transformers versions expose kernels on each layer.
                    # Newer releases dispatch inside the upstream forward.
                    if hasattr(gdn, "chunk_gated_delta_rule"):
                        gdn.causal_conv1d_fn, gdn.chunk_gated_delta_rule = kernels
                    # The trained layer applies the unfused Qwen gate norm after the recurrence.
                    gdn.norm = qwen.Qwen3_5RMSNormGated(gdn.head_v_dim, eps=config.rms_norm_eps)

        self.load_state_dict({**state, "norm.weight": norm}, assign=True, strict=True)
        with torch.device(device):
            self.rotary = qwen.Qwen3_5TextRotaryEmbedding(config)
        self.requires_grad_(False)
        self.eval()

    def positions(self, length, dtype):
        """Use the same position on all three Qwen rotary axes for a single song."""
        device = self.rotary.inv_freq.device
        ids = torch.arange(length, device=device)[None, :]
        return self.rotary(torch.empty(0, device=device, dtype=dtype), ids)

    def forward(self, hidden, positions, mask=None, reverse=None):
        """Alternate GDN scan direction on the backbone and leave the text encoders causal."""
        for index, layer in enumerate(self.layers):
            if hasattr(layer, "self_attn"):
                hidden = layer(hidden, position_embeddings=positions, attention_mask=mask)
            elif self.bidirectional and index % 2:
                # Only GDN mixes positions here. The residual, norms and MLP are
                # position-wise, so running the entire layer in scan order is equivalent.
                # The involution reverses valid rows and leaves padding in its original place.
                hidden = layer(hidden[:, reverse], position_embeddings=positions)[:, reverse]
            else:
                hidden = layer(hidden, position_embeddings=positions)
        return self.norm(hidden)
