"""Prefix-masked mixture of transformers with reusable context K/V."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ...config import MoTConfig


@dataclass(frozen=True)
class MoTLayerCache:
    """One context layer's projected keys and values `[B,H,L,Dh]`."""

    keys: Tensor
    values: Tensor


@dataclass(frozen=True)
class MoTContextCache:
    """Layer-aligned context K/V and padding mask reusable across flow steps."""

    layers: tuple[MoTLayerCache, ...]
    padding_mask: Tensor


@dataclass(frozen=True)
class MoTStateCache:
    """Layer-aligned state K/V produced by a context-to-state bridge."""

    layers: tuple[MoTLayerCache, ...]
    padding_mask: Tensor


def _validate_tokens(tokens: Tensor, d_model: int, name: str) -> None:
    if tokens.ndim != 3 or tokens.shape[-1] != d_model:
        raise ValueError(f"{name} must have shape [B,L,{d_model}], got {tuple(tokens.shape)}")


def _validate_padding_mask(mask: Tensor | None, tokens: Tensor, name: str) -> Tensor:
    expected = tokens.shape[:2]
    if mask is None:
        return torch.zeros(expected, dtype=torch.bool, device=tokens.device)
    if mask.shape != expected:
        raise ValueError(f"{name} must have shape {tuple(expected)}, got {tuple(mask.shape)}")
    return mask.to(device=tokens.device, dtype=torch.bool)


class _ExpertKV(nn.Module):
    """Per-expert normalized K/V; sufficient for the final prefix layer.

    The projection is stored as one ``D -> 2D`` matrix.  ``chunk`` only creates
    views into its output, so K/V remain one GEMM and two head reshapes.
    """

    def __init__(self, d_model: int, config: MoTConfig, *, project_query: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = config.num_heads
        self.head_dim = d_model // config.num_heads
        self.attention_norm = nn.LayerNorm(d_model)
        if project_query:
            self.qkv = nn.Linear(d_model, 3 * d_model)
        else:
            self.kv = nn.Linear(d_model, 2 * d_model)

    def _split_heads(self, tokens: Tensor) -> Tensor:
        """Reshape `[B,L,D]` projections into multi-head `[B,H,L,Dh]` views."""

        batch_size, length, _ = tokens.shape
        return tokens.reshape(batch_size, length, self.num_heads, self.head_dim).transpose(1, 2)

    def project_kv(self, tokens: Tensor, *, normalized: bool = False) -> tuple[Tensor, Tensor]:
        """Return K/V heads from one packed projection."""

        normalized_tokens = tokens if normalized else self.attention_norm(tokens)
        key, value = self.kv(normalized_tokens).chunk(2, dim=-1)
        return self._split_heads(key), self._split_heads(value)

    def _load_from_state_dict(
        self, state_dict: dict[str, Tensor], prefix: str, local_metadata: dict[str, object],
        strict: bool, missing_keys: list[str], unexpected_keys: list[str], error_msgs: list[str],
    ) -> None:
        # Only checkpoint loading concatenates weights. Every forward uses
        # the packed parameter allocated directly by the constructor.
        packed = "qkv" if hasattr(self, "qkv") else "kv"
        parts = ("query", "key", "value") if packed == "qkv" else ("key", "value")
        required = [prefix + part + "." + suffix for part in parts for suffix in ("weight", "bias")]
        if prefix + packed + ".weight" not in state_dict and all(name in state_dict for name in required):
            for suffix in ("weight", "bias"):
                state_dict[prefix + packed + "." + suffix] = torch.cat(
                    [state_dict[prefix + part + "." + suffix] for part in parts], dim=0,
                )
            for name in required:
                state_dict.pop(name)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


class _ExpertLayer(_ExpertKV):
    """Transformer layer with one packed Q/K/V projection."""

    def __init__(self, d_model: int, config: MoTConfig, modulate_action: bool = False) -> None:
        super().__init__(d_model, config, project_query=True)
        self.output = nn.Linear(d_model, d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, config.dim_feedforward),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.dim_feedforward, d_model),
        )
        self.dropout = nn.Dropout(config.dropout)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model)) if modulate_action else None
        if self.modulation is not None:
            nn.init.zeros_(self.modulation[-1].weight)
            nn.init.zeros_(self.modulation[-1].bias)

    def project_qkv(self, tokens: Tensor, *, normalized: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        """Return Q/K/V heads from one packed projection."""

        normalized_tokens = tokens if normalized else self.attention_norm(tokens)
        query, key, value = self.qkv(normalized_tokens).chunk(3, dim=-1)
        return self._split_heads(query), self._split_heads(key), self._split_heads(value)

    def project_kv(self, tokens: Tensor, *, normalized: bool = False) -> tuple[Tensor, Tensor]:
        """Project only K/V rows when the final state layer has no consumers of Q."""

        normalized_tokens = tokens if normalized else self.attention_norm(tokens)
        key, value = F.linear(
            normalized_tokens, self.qkv.weight[self.d_model:], self.qkv.bias[self.d_model:]
        ).chunk(2, dim=-1)
        return self._split_heads(key), self._split_heads(value)

    def forward(
        self,
        tokens: Tensor,
        attention_mask: Tensor,
        query_padding_mask: Tensor,
        prefix_keys: tuple[Tensor, ...] = (),
        prefix_values: tuple[Tensor, ...] = (),
        time_condition: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Update a stream and return its pre-update K/V for downstream readers.

        Context reads itself; state/action additionally read the supplied
        prefix. Only action calls supply time, so state bypasses modulation.
        This tensor-only layer boundary supports fullgraph compilation.
        """

        attention_input = self.attention_norm(tokens)
        modulation = None
        if time_condition is not None:
            assert self.modulation is not None
            modulation = self.modulation(time_condition).unsqueeze(1).chunk(6, dim=-1)
            scale_attn, shift_attn = modulation[:2]
            attention_input = (1 + scale_attn) * attention_input + shift_attn
        queries, own_keys, own_values = self.project_qkv(attention_input, normalized=True)
        keys, values = own_keys, own_values
        if prefix_keys:
            keys = torch.cat((*prefix_keys, own_keys), dim=2)
            values = torch.cat((*prefix_values, own_values), dim=2)
        updated = self.update(tokens, queries, keys, values, attention_mask, query_padding_mask, modulation)
        return updated, own_keys, own_values

    def update(
        self,
        tokens: Tensor,
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        attention_mask: Tensor,
        query_padding_mask: Tensor,
        modulation: tuple[Tensor, ...] | None = None,
    ) -> Tensor:
        """Update expert tokens using supplied keys and values."""

        attended = F.scaled_dot_product_attention(
            queries,
            keys,
            values,
            attn_mask=attention_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(tokens.shape)
        attention_residual = self.dropout(self.output(attended))
        if modulation is None:
            tokens = tokens + attention_residual
            tokens = tokens + self.dropout(self.ffn(self.ffn_norm(tokens)))
        else:
            _, _, gate_attn, shift_ffn, scale_ffn, gate_ffn = modulation
            tokens = tokens + gate_attn * attention_residual
            ffn_input = (1 + scale_ffn) * self.ffn_norm(tokens) + shift_ffn
            tokens = tokens + gate_ffn * self.dropout(self.ffn(ffn_input))
        return tokens.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)


class PrefixMoT(nn.Module):
    """Encode context, optionally bridge state, then decode noisy actions."""

    def __init__(self, d_model: int, config: MoTConfig) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.state_mode = config.state_mode
        self.time_conditioning = config.time_conditioning
        if self.time_conditioning not in {"additive", "adaln_zero"}:
            raise ValueError("unsupported mot.time_conditioning")
        if self.time_conditioning == "adaln_zero" and self.state_mode == "action":
            raise ValueError("adaln_zero requires bridge or action_shared state mode")
        # Bridge mode lets the state stream use the final context layer's
        # query/FFN; action_shared keeps the cheaper final KV-only layer.
        if self.state_mode == "bridge":
            self.context_layers = nn.ModuleList([_ExpertLayer(d_model, config) for _ in range(config.num_layers)])
        else:
            self.context_layers = nn.ModuleList(
                [_ExpertLayer(d_model, config) for _ in range(config.num_layers - 1)]
                + [_ExpertKV(d_model, config)]
            )
        self.action_layers = nn.ModuleList([
            _ExpertLayer(d_model, config, modulate_action=self.time_conditioning == "adaln_zero")
            for _ in range(config.num_layers)
        ])
        self.action_output_norm = nn.LayerNorm(d_model)

    def encode_context(self, tokens: Tensor, padding_mask: Tensor | None = None) -> MoTContextCache:
        """Encode `[B,Lc,D]` prefix tokens and cache each layer's projected K/V."""

        _validate_tokens(tokens, self.d_model, "context tokens")
        padding_mask = _validate_padding_mask(padding_mask, tokens, "context padding_mask")
        if padding_mask.all(dim=1).any():
            raise ValueError("each sample must contain at least one valid context token")

        hidden = tokens.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        caches = []
        attention_mask = ~padding_mask[:, None, None, :]
        for index, layer in enumerate(self.context_layers):
            if isinstance(layer, _ExpertLayer) and index < len(self.context_layers) - 1:
                hidden, keys, values = layer(hidden, attention_mask, padding_mask)
            else:
                keys, values = layer.project_kv(hidden)
            caches.append(MoTLayerCache(keys=keys, values=values))
        return MoTContextCache(
            layers=tuple(caches),
            padding_mask=padding_mask,
        )

    def encode_state(self, tokens: Tensor, context: MoTContextCache) -> MoTStateCache:
        """Encode state with masked context-to-state attention and cache its K/V.

        ``bridge`` reuses context expert layers for state, while
        ``action_shared`` reuses action expert layers. In both modes state
        queries can read context and previous state tokens, but never action
        tokens.
        """

        if self.state_mode not in {"bridge", "action_shared"}:
            raise ValueError("encode_state requires mot.state_mode='bridge' or 'action_shared'")
        _validate_tokens(tokens, self.d_model, "state tokens")
        state_layers = self.context_layers if self.state_mode == "bridge" else self.action_layers
        if len(context.layers) != len(state_layers):
            raise ValueError("context cache has an incompatible number of layers")
        state_padding = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        key_padding = torch.cat((context.padding_mask, state_padding), dim=1)
        attention_mask = ~key_padding[:, None, None, :]
        hidden = tokens
        caches = []
        for index, (layer, cached) in enumerate(zip(state_layers, context.layers, strict=True)):
            if not isinstance(layer, _ExpertLayer):
                raise ValueError("state encoding requires full transformer layers")
            # The final state hidden is not consumed: the action stream reads
            # the pre-update state K/V at each layer. Skip that dead update.
            if index < len(state_layers) - 1:
                hidden, state_keys, state_values = layer(
                    hidden, attention_mask, state_padding, (cached.keys,), (cached.values,),
                )
            else:
                state_keys, state_values = layer.project_kv(hidden)
            caches.append(MoTLayerCache(keys=state_keys, values=state_values))
        return MoTStateCache(layers=tuple(caches), padding_mask=state_padding)

    def decode_action(
        self,
        tokens: Tensor,
        context: MoTContextCache,
        padding_mask: Tensor | None = None,
        state: MoTStateCache | None = None,
        time_condition: Tensor | None = None,
    ) -> Tensor:
        """Decode actions; adaLN-Zero requires projected flow time `[B,D]`.

        Only action Q/K/V and residuals receive modulation. Context/state
        caches are encoded once without time and reused across flow steps.
        """

        _validate_tokens(tokens, self.d_model, "action tokens")
        if self.time_conditioning == "adaln_zero":
            if time_condition is None or time_condition.shape != (tokens.shape[0], self.d_model):
                raise ValueError(f"time_condition must have shape {(tokens.shape[0], self.d_model)}")
            if time_condition.device != tokens.device:
                raise ValueError("time_condition and action tokens must be on the same device")
            if not time_condition.is_floating_point() or not torch.isfinite(time_condition).all():
                raise ValueError("time_condition must contain finite floating-point values")
        elif time_condition is not None:
            raise ValueError("time_condition is only supported with adaln_zero")
        padding_mask = _validate_padding_mask(padding_mask, tokens, "action padding_mask")
        if tokens.shape[0] != context.padding_mask.shape[0]:
            raise ValueError("action and context batch sizes must match")
        if len(context.layers) != len(self.action_layers):
            raise ValueError("context cache has an incompatible number of layers")
        if state is not None:
            if self.state_mode not in {"bridge", "action_shared"}:
                raise ValueError("state cache requires bridge or action_shared state mode")
            if len(state.layers) != len(self.action_layers):
                raise ValueError("state cache has an incompatible number of layers")
            if state.padding_mask.shape[0] != tokens.shape[0]:
                raise ValueError("state cache and action tokens must have matching batch sizes")
            if state.padding_mask.device != tokens.device:
                raise ValueError("state cache and action tokens must be on the same device")

        hidden = tokens.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        if state is None:
            joint_padding_mask = torch.cat((context.padding_mask, padding_mask), dim=1)
        else:
            joint_padding_mask = torch.cat((context.padding_mask, state.padding_mask, padding_mask), dim=1)
        attention_mask = ~joint_padding_mask[:, None, None, :]
        for index, (layer, cached) in enumerate(zip(self.action_layers, context.layers, strict=True)):
            keys, values = (cached.keys,), (cached.values,)
            if state is not None:
                state_layer = state.layers[index]
                keys += (state_layer.keys,)
                values += (state_layer.values,)
            hidden, _, _ = layer(
                hidden, attention_mask, padding_mask, keys, values, time_condition,
            )
        return self.action_output_norm(hidden).masked_fill(padding_mask.unsqueeze(-1), 0.0)

    def compile_layers(self) -> None:
        """Compile complete expert layers without changing state-dict parameter names.

        Validation stays in the eager public methods. Default Inductor mode
        compiles forward/backward without manual CUDA graph capture.
        """

        for layer in (*self.context_layers, *self.action_layers):
            if isinstance(layer, _ExpertLayer):
                layer.compile(fullgraph=True, dynamic=False)
