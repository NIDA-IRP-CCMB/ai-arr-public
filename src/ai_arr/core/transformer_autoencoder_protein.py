import torch
import torch.nn as nn
import random
import ai_arr.config as config
from typing import Literal

# Set reproducibility seed
random.seed(config.seed)
torch.manual_seed(config.seed)
torch.cuda.manual_seed_all(config.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def ensure_decoder_mask_coverage(decoder_mask: torch.Tensor) -> torch.Tensor:
    """Ensure every sample has at least one hidden decoder value."""
    if decoder_mask.ndim < 2 or decoder_mask.shape[0] == 0:
        raise ValueError("decoder_mask must contain a non-empty batch")
    flat_mask = decoder_mask.reshape(decoder_mask.shape[0], -1)
    if flat_mask.shape[1] == 0:
        raise ValueError("decoder_mask must contain at least one value per sample")
    missing_hidden = ~flat_mask.any(dim=1)
    flat_mask[:, 0].logical_or_(missing_hidden)
    return decoder_mask


# -----------------------------------------------------------------------------
# Building blocks
# -----------------------------------------------------------------------------

class PMA(nn.Module):
    """
    Pooling by Multi-head Attention (Set Transformer readout). It was introduced in the Set Transformer architecture to
    create a fixed-size, permutation-invariant summary of an input set of features. It is an advanced form of pooling
    that replaces simple operations like mean or max pooling, allowing the model to learn how to best aggregate the information.

    Given a set Z (B, N, d), returns r pooled tokens (B, r, d) using learned queries.
    """

    def __init__(self, d_model: int, r: int, nhead: int):
        super().__init__()
        self.r = r

        # It defines the r learnable query vectors (seeds), which are fixed parameters of the model that are conceptually shared in two ways:
        # Shared Across Batches: Their weight values persist across training steps (batches), only changing when the optimizer updates the model
        # - it's a nn.Parameter so it's learned during training.
        # Shared Across Samples in a Batch: The shape (1, r, d_model) correctly represents r query vectors, with the first dimension being 1
        # because it is shared across all samples in a batch. During a single forward pass, the same set of r vectors is copied/broadcast to
        # act as the attention queries for every individual input set in that batch.
        self.seed = nn.Parameter(torch.randn(1, r, d_model))

        # This instantiates the multi-head attention block that will perform the pooling operation.
        self.mha = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.last_attn = None

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        """
        Computes the forward pass for the pooling operation using a multi-head attention
        mechanism.

        The method leverages a query tensor that is expanded for batch size and used
        in conjunction with the input tensor. It performs a multi-head attention
        operation to compute pooled representations. The output tensor contains the pooled
        vectors derived from the input.

        :param Z: Input tensor of shape (B, N, d), where B is the batch size, N is the sequence
                  length, and d is the feature dimension.
        :return: Tensor of shape (B, r, d), where r is the number of pooled vectors, derived
                 after applying the multi-head attention mechanism.
        """
        B, N, d = Z.shape
        Q = self.seed.expand(B, -1, -1)  # (B, r, d)
        # Performs the multi-head attention that computes the r pooled vectors.
        # Need attention weights; average over heads to keep shape compact (B, r, N)
        Y, attn = self.mha(Q, Z, Z, need_weights=True, average_attn_weights=True)
        self.last_attn = attn  # (B, r, N)
        return Y  # (B, r, d)


class TransformerEncoderLayerWithAttention_ri(nn.Module):
    """
    A single transformer encoder layer with self-attention and attention weight tracking.
    It re-implements but does not inherit from PyTorch's TransformerEncoderLayer (nn.TransformerEncoderLayer).

    Batch-first MultiheadAttention + FFN + Post-LN residual.
    Caches attention weights in .attn_weights

    Attributes:
        self_attn (nn.MultiheadAttention): Multi-head self-attention mechanism.
        linear1 (nn.Linear): First layer of feedforward network.
        linear2 (nn.Linear): Second layer of feedforward network.
        norm1 (nn.LayerNorm): Layer normalization after self-attention block.
        norm2 (nn.LayerNorm): Layer normalization after feedforward block.
        dropout, dropout1, dropout2 (nn.Dropout): Dropout layers for regularization.
        activation (nn.Module): Activation function used in feedforward block.
        attn_weights (torch.Tensor): Cached attention weights from last forward pass.
    """

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        # modern Transformers typically use GELU, not ReLU, because:
        # GELU is smoother, has non-zero gradients everywhere
        # Better for deep networks - reduces "dead ReLU" problems
        # but so far our networks have been "shallow", i.e., 2-6 layers, so ReLU is fine
        self.activation = nn.ReLU()

        self.attn_weights = None  # Cached attention weights, shape (B, heads, S, S) where S = num_tokens

    def forward(self, src):
        # src: (B, S, d)
        src2, attn = self.self_attn(src, src, src, need_weights=True, average_attn_weights=False)
        self.attn_weights = attn  # (B, heads, S, S)
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout2(src2))
        return src


class TransformerAutoEncoderOld(nn.Module):
    """
    todo: it is supposed to be obsolete, the function can be replicated exactly using the "mean" option of the TransformerEncoderWithAttentionReadout class
    todo: keep it for a while just in case something is not detected.
    Transformer-based autoencoder.

    Input is a frame of shape (B, num_tokens, input_dim). The model applies
    attention across residues or frames (tokens) to learn structural relationships and optionally
    compresses representations via a latent bottleneck.

    Attributes:
        input_proj (nn.Linear): Projects token features to d_model.
        pos_embedding (nn.Parameter): Learnable positional encoding for tokens.
        encoder_layers (nn.ModuleList): Stack of attention encoder layers.
        latent_encoder / latent_decoder (nn.Linear): Optional latent bottleneck layers.
        decoder (nn.TransformerDecoder): Sequence decoder.
        output_proj (nn.Linear): Projects back to token input space.
    """

    def __init__(self,
                 input_dim=3,
                 num_tokens=62,
                 d_model=128,
                 nhead=4,
                 num_layers=4,
                 dim_feedforward=256,
                 dropout=0.1,
                 use_latent_layer=False,
                 latent_dim=None):
        super().__init__()

        self.input_dim = input_dim
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.use_latent_layer = use_latent_layer
        self.latent_dim = latent_dim if use_latent_layer else d_model
        if self.use_latent_layer:
            assert latent_dim is not None, "latent_dim must be set when use_latent_layer=True"

        # encoder
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_tokens, d_model))
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayerWithAttention_ri(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])

        if self.use_latent_layer:
            assert latent_dim is not None, "latent_dim must be set when use_latent_layer is True"
            self.latent_encoder = nn.Linear(d_model, latent_dim)
            self.latent_decoder = nn.Linear(latent_dim, d_model)

        # decoder
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, input_dim)

        self.encoder_hidden_states = None

    def forward(self, x, return_attention=False, return_latent=False):
        """
        Forward pass through the Transformer Autoencoder.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_tokens, input_dim).
            return_attention (bool): If True, returns full attention map.
            return_latent (bool): If True, also returns latent embedding (if enabled) or mean encoder output.

        Returns:
            torch.Tensor: Reconstructed input.
            torch.Tensor (optional): Latent embedding for each structure.
            torch.Tensor (optional): Stacked attention weights if return_attention=True.
        """
        batch_size, num_tokens, _ = x.shape
        assert num_tokens == self.num_tokens, f"Expected num_tokens={self.num_tokens}, got {num_tokens}"
        x_proj = self.input_proj(x)  # (batch_size, num_tokens, d_model)
        x_input = x_proj + self.pos_embedding  # (batch_size, num_tokens, d_model)

        hidden = x_input
        attentions = []
        for layer in self.encoder_layers:
            hidden = layer(hidden)
            if return_attention:
                attentions.append(layer.attn_weights)  # (batch_size, num_heads, num_tokens, num_tokens)

        self.encoder_hidden_states = hidden  # For external access

        if self.use_latent_layer:
            latent = self.latent_encoder(hidden.mean(dim=1))  # (batch_size, latent_dim)
            expanded = self.latent_decoder(latent)  # (batch_size, d_model)
            # memory = expanded.unsqueeze(1).repeat(1, num_tokens, 1)  # (batch_size, num_tokens, d_model)
            memory = expanded.unsqueeze(1).expand(batch_size, num_tokens, -1)  # (batch_size,num_tokens,d)
        else:
            latent = hidden.mean(dim=1)
            memory = hidden

        # decode
        x_decoded = self.decoder(x_input, memory)  # (batch_size, num_tokens, d_model)
        out = self.output_proj(x_decoded)  # (batch_size, num_tokens, input_dim)

        if return_attention and return_latent:
            attn_tensor = torch.stack(attentions, dim=1)
            return out, latent, attn_tensor
        if return_latent:
            return out, latent
        if return_attention:
            attn_tensor = torch.stack(attentions, dim=1)
            return out, attn_tensor
        return out

    def get_attention_maps(self):
        return [layer.attn_weights for layer in self.encoder_layers]


class TransformerAutoEncoder(nn.Module):
    """
    Transformer autoencoder with attention-based readout instead of mean pooling.

    Highlights:
    - Supports multiple readout options:
      * 'cls': prepend a [CLS] token and use it as the readout.
      * 'pma': use PMA(r) to produce r slot embeddings, then mix them via attention into a single latent.
      * 'mean': simple mean pooling over tokens (like TransformerAutoEncoder).
    - Optional latent bottleneck maps the readout to latent_dim and back for decoding.

    Args:
        input_dim: feature dimension per token
        num_tokens: number of tokens
        d_model, nhead, num_layers, dim_feedforward, dropout: transformer hyperparameters
        readout: 'cls', 'pma', or 'mean'
        r: number of PMA slots if readout='pma'
        use_latent_layer: whether to use a latent bottleneck
        latent_dim: latent size if use_latent_layer=True
    """

    def __init__(self,
                 input_dim=3,
                 num_tokens=62,
                 d_model=128,
                 nhead=4,
                 num_layers=4,
                 dim_feedforward=256,
                 dropout=0.1,
                 readout: Literal["cls", "pma", "mean"] = "mean",
                 r: int = 4,
                 use_latent_layer: bool = True,
                 latent_dim: int | None = None,
                 decoder_input_mode: Literal["input", "masked_input"] = "input",
                 decoder_mask_prob: float = 0.0,
                 decoder_mask_granularity: Literal["feature", "token"] = "feature"):
        super().__init__()

        valid_readouts = {"cls", "pma", "mean"}
        if readout not in valid_readouts:
            raise ValueError(
                f"Unsupported readout {readout!r}; expected one of {sorted(valid_readouts)}"
            )
        valid_decoder_input_modes = {"input", "masked_input"}
        if decoder_input_mode not in valid_decoder_input_modes:
            raise ValueError(
                "decoder_input_mode must be one of "
                f"{sorted(valid_decoder_input_modes)}, got {decoder_input_mode!r}"
            )
        valid_mask_granularities = {"feature", "token"}
        if decoder_mask_granularity not in valid_mask_granularities:
            raise ValueError(
                "decoder_mask_granularity must be one of "
                f"{sorted(valid_mask_granularities)}, got {decoder_mask_granularity!r}"
            )
        decoder_mask_prob = float(decoder_mask_prob)
        if not 0.0 <= decoder_mask_prob <= 1.0:
            raise ValueError(
                f"decoder_mask_prob must be between 0 and 1, got {decoder_mask_prob}"
            )

        self.input_dim = input_dim
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.readout = readout
        self.r = r if readout == "pma" else 1
        self.use_latent_layer = use_latent_layer
        self.latent_dim = latent_dim if use_latent_layer else d_model
        self.decoder_input_mode = decoder_input_mode
        self.decoder_mask_prob = decoder_mask_prob
        self.decoder_mask_granularity = decoder_mask_granularity
        if self.use_latent_layer:
            assert latent_dim is not None, "latent_dim must be set when use_latent_layer=True"

        # encoder
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_tokens, d_model))
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayerWithAttention_ri(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])

        # attention readout over tokens
        if self.readout == "cls":
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
            self.cls_pos = nn.Parameter(torch.randn(1, 1, d_model))
            self.space_readout = None
        elif self.readout == "mean":
            self.cls_token = None
            self.space_readout = None
        else:
            self.cls_token = None
            self.space_readout = PMA(d_model, r=self.r, nhead=nhead)

        # slot mixer (only for cls/pma)
        if self.readout in {"cls", "pma"}:
            self.win_token = nn.Parameter(torch.randn(1, 1, d_model))
            self.slot_mha = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        else:
            self.win_token = None
            self.slot_mha = None
        self.last_slot_mixer_attn = None

        # Only create projection layers if using latent bottleneck
        if self.use_latent_layer:
            self.latent_encoder = nn.Linear(d_model, self.latent_dim)
            self.latent_decoder = nn.Linear(self.latent_dim, d_model)
        else:
            self.latent_encoder = None
            self.latent_decoder = None

        # decoder
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, input_dim)
        if self.decoder_input_mode == "masked_input":
            self.decoder_mask_value = nn.Parameter(torch.zeros(1, 1, input_dim))

        self.encoder_hidden_states = None

    def _validate_decoder_mask(self, x: torch.Tensor, decoder_mask: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, input_dim = x.shape
        if self.decoder_mask_granularity == "feature":
            expected_shape = (batch_size, num_tokens, input_dim)
            if tuple(decoder_mask.shape) != expected_shape:
                raise ValueError(
                    f"feature decoder_mask must have shape {expected_shape}, "
                    f"got {tuple(decoder_mask.shape)}"
                )
        else:
            if decoder_mask.ndim == 2:
                decoder_mask = decoder_mask.unsqueeze(-1)
            expected_shape = (batch_size, num_tokens, 1)
            if tuple(decoder_mask.shape) != expected_shape:
                raise ValueError(
                    f"token decoder_mask must have shape {expected_shape}, "
                    f"got {tuple(decoder_mask.shape)}"
                )
        return decoder_mask.to(device=x.device, dtype=torch.bool)

    def _build_decoder_tokens(
            self,
            x: torch.Tensor,
            x_tokens: torch.Tensor,
            decoder_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if decoder_mask is not None and self.decoder_input_mode != "masked_input":
            raise ValueError("decoder_mask requires decoder_input_mode='masked_input'")

        if self.decoder_input_mode != "masked_input":
            return x_tokens, None

        if decoder_mask is None and self.training and self.decoder_mask_prob > 0.0:
            if self.decoder_mask_granularity == "feature":
                decoder_mask = torch.rand_like(x) < self.decoder_mask_prob
            else:
                decoder_mask = torch.rand(
                    x.shape[0], x.shape[1], 1, device=x.device
                ) < self.decoder_mask_prob
            decoder_mask = ensure_decoder_mask_coverage(decoder_mask)
        elif decoder_mask is not None:
            decoder_mask = self._validate_decoder_mask(x, decoder_mask)

        if decoder_mask is None:
            return x_tokens, None

        expanded_mask = decoder_mask
        if self.decoder_mask_granularity == "token":
            expanded_mask = decoder_mask.expand_as(x)
        mask_value = self.decoder_mask_value.to(dtype=x.dtype).expand_as(x)
        decoder_input = torch.where(expanded_mask, mask_value, x)
        decoder_tokens = self.input_proj(decoder_input) + self.pos_embedding
        return decoder_tokens, decoder_mask

    @staticmethod
    def _append_decoder_mask(result, decoder_mask, return_decoder_mask):
        if not return_decoder_mask:
            return result
        if isinstance(result, tuple):
            return *result, decoder_mask
        return result, decoder_mask

    def _encode(
            self,
            x: torch.Tensor,
            *,
            return_attention: bool,
            return_pma_attention: bool,
    ):
        if return_pma_attention and self.readout != "pma":
            raise ValueError("PMA attention is only available when readout='pma'")

        batch_size, num_tokens, input_dim = x.shape
        assert num_tokens == self.num_tokens, f"Expected num_tokens={self.num_tokens}, got {num_tokens}"
        if input_dim != self.input_dim:
            raise ValueError(f"Expected input_dim={self.input_dim}, got {input_dim}")

        x_proj = self.input_proj(x)
        x_tokens = x_proj + self.pos_embedding

        if self.readout == "cls":
            cls = self.cls_token.expand(batch_size, 1, self.d_model)
            cls = cls + self.cls_pos
            hidden = torch.cat([cls, x_tokens], dim=1)
        else:
            hidden = x_tokens

        attentions = []
        for layer in self.encoder_layers:
            hidden = layer(hidden)
            if return_attention:
                attentions.append(layer.attn_weights)

        self.encoder_hidden_states = hidden
        pma_attention = None

        if self.readout == "cls":
            slots = hidden[:, 0:1, :]
            latent = mix_slots_to_latent(
                slots,
                self.win_token,
                self.slot_mha,
                self.latent_encoder if self.use_latent_layer else None,
            )
        elif self.readout == "mean":
            latent_pooled = hidden.mean(dim=1)
            latent = (
                self.latent_encoder(latent_pooled)
                if self.use_latent_layer
                else latent_pooled
            )
        else:
            slots = self.space_readout(hidden)
            if return_pma_attention:
                pma_attention = self.space_readout.last_attn
            latent, self.last_slot_mixer_attn = mix_slots_to_latent(
                slots,
                self.win_token,
                self.slot_mha,
                self.latent_encoder if self.use_latent_layer else None,
                return_attention=True,
            )

        attention = torch.stack(attentions, dim=1) if return_attention else None
        return x_tokens, latent, attention, pma_attention

    def encode_for_analysis(
            self,
            x: torch.Tensor,
            *,
            return_pma_attention: bool = False,
    ):
        """Return latent and attention tensors without running the decoder."""
        _, latent, attention, pma_attention = self._encode(
            x,
            return_attention=True,
            return_pma_attention=return_pma_attention,
        )
        if return_pma_attention:
            return latent, attention, pma_attention
        return latent, attention

    def forward(self, x: torch.Tensor, return_attention: bool = False, return_latent: bool = False,
                return_pma_attention: bool = False,
                decoder_mask: torch.Tensor | None = None,
                return_decoder_mask: bool = False,
                latent_ablation: Literal["normal", "zero", "shuffle"] = "normal",
                latent_permutation: torch.Tensor | None = None,
                ):
        """
        x: (batch_size, num_tokens, input_dim)
        Returns:
          recon: (batch_size, num_tokens, input_dim)
          optional: latent and/or stacked attentions from encoder layers
        """
        if return_pma_attention and self.readout != "pma":
            raise ValueError("PMA attention is only available when readout='pma'")
        valid_latent_ablations = {"normal", "zero", "shuffle"}
        if latent_ablation not in valid_latent_ablations:
            raise ValueError(
                f"latent_ablation must be one of {sorted(valid_latent_ablations)}, "
                f"got {latent_ablation!r}"
            )
        if latent_ablation != "normal" and not self.use_latent_layer:
            raise ValueError("latent ablation requires use_latent_layer=True")
        if latent_permutation is not None and latent_ablation != "shuffle":
            raise ValueError("latent_permutation requires latent_ablation='shuffle'")

        batch_size, num_tokens, _ = x.shape
        x_tokens, latent, attn_tensor, pma_attn_to_return = self._encode(
            x,
            return_attention=return_attention,
            return_pma_attention=return_pma_attention,
        )

        # build decoder memory from latent
        if self.use_latent_layer:
            if latent_ablation == "zero":
                decoder_latent = torch.zeros_like(latent)
            elif latent_ablation == "shuffle":
                if batch_size < 2:
                    raise ValueError("shuffled latent ablation requires at least two samples")
                if latent_permutation is None:
                    decoder_latent = latent.roll(shifts=1, dims=0)
                else:
                    if tuple(latent_permutation.shape) != (batch_size,):
                        raise ValueError(
                            "latent_permutation must contain one index per sample, "
                            f"got shape {tuple(latent_permutation.shape)}"
                        )
                    permutation = latent_permutation.to(device=latent.device, dtype=torch.long)
                    if not torch.equal(
                            torch.sort(permutation).values,
                            torch.arange(batch_size, device=latent.device),
                    ):
                        raise ValueError("latent_permutation must be a permutation of batch indices")
                    decoder_latent = latent.index_select(0, permutation)
            else:
                decoder_latent = latent
            memory = self.latent_decoder(decoder_latent)
            memory = memory.unsqueeze(1).expand(batch_size, num_tokens, -1)  # (B,num_tokens,d)
        else:
            memory = latent.unsqueeze(1).expand(batch_size, num_tokens, -1)  # (B, num_tokens, d)

        # -----decode-----
        # the decoder should be conditioned on the original encoder input (or a copy of it), not on the post-attention
        # hidden states that come out of the encoder layers.
        # so use x_input but not hidden
        decoder_tokens, actual_decoder_mask = self._build_decoder_tokens(
            x,
            x_tokens,
            decoder_mask,
        )
        x_decoded = self.decoder(decoder_tokens, memory)  # (batch_size,num_tokens,d)
        out = self.output_proj(x_decoded)  # (batch_size,num_tokens,input_dim)

        # -----returns-----
        if return_attention and return_latent and return_pma_attention and pma_attn_to_return is not None:
            result = out, latent, attn_tensor, pma_attn_to_return
            return self._append_decoder_mask(result, actual_decoder_mask, return_decoder_mask)

        if return_attention and return_latent:
            result = out, latent, attn_tensor
            return self._append_decoder_mask(result, actual_decoder_mask, return_decoder_mask)

        # allow (out, pma_attn) when only return_pma_attention=True
        if return_pma_attention and self.readout == "pma":
            result = out, pma_attn_to_return
            return self._append_decoder_mask(result, actual_decoder_mask, return_decoder_mask)

        if return_latent:
            result = out, latent
            return self._append_decoder_mask(result, actual_decoder_mask, return_decoder_mask)

        if return_attention:
            result = out, attn_tensor
            return self._append_decoder_mask(result, actual_decoder_mask, return_decoder_mask)

        return self._append_decoder_mask(out, actual_decoder_mask, return_decoder_mask)

    def get_attention_maps(self):
        return [layer.attn_weights for layer in self.encoder_layers]


def mix_slots_to_latent(
        slot_summ,
        query_token,
        slot_mha,
        latent_proj,
        return_attention: bool = False,
):
    """
    Aggregates across multiple slots and projects the result into a latent
    space. This function utilizes a learned window token as a query to
    combine input slot summaries using multi-head attention, and then
    projects the result into a latent representation.

    :param slot_summ: Tensor of shape (B, S, d), where B is the batch size,
        S is the number of slots, and d is the feature dimension of each
        slot. Represents the slot summaries to be aggregated.
    :param query_token: Tensor of shape (1, 1, d), a learned query token used
        to aggregate across the slots.
    :param slot_mha: Multi-head attention layer accepting query, key, and
        value inputs. The keys and values correspond to the slot summaries
        while the query corresponds to the learned window token.
    :param latent_proj: Linear projection layer used to map the output from
        the multi-head attention (feature dimension d) to the latent space
        dimension.
    :param return_attention: If True, also return the final slot-mixer attention
        weights with shape (B, S), averaged across attention heads.
    :return: A tensor of shape (B, latent_dim), or a tuple of that tensor and
        slot-mixer attention weights when `return_attention` is True.
    """
    B, S, d = slot_summ.shape
    # Reuses a learned window token as a single query per batch to aggregate across the S slots.
    q = query_token.expand(B, 1, d)  # reuse as query
    # Multi-head attention with: Query: q (shape B, 1, d); Keys/Values: slot_summ (shape B, S, d)
    # This computes a weighted combination of the S slot vectors, producing y of shape (B, 1, d).
    y, slot_attention = slot_mha(
        q,
        slot_summ,
        slot_summ,
        need_weights=True,
        average_attn_weights=True,
    )
    # Removes the length-1 dimension
    y = y.squeeze(1)  # (B, d)
    if latent_proj is not None:
        # linearly maps d → latent_dim.
        latent = latent_proj(y)  # (B, latent_dim)
    else:
        latent = y  # (B, d)

    if return_attention:
        return latent, slot_attention.squeeze(1)
    return latent
