from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

seq_max_len = 210


def _split_heads(x, n_heads):
    # x = [batch size, len, hid dim] -> [batch size, n heads, len, head dim]
    batch_size, length, hid_dim = x.shape
    return x.view(batch_size, length, n_heads, hid_dim // n_heads).transpose(1, 2)


def _attend(mha, query, key, value, mask):
    """
    Scaled dot-product attention using the output projection and dropout rate of the
    nn.MultiheadAttention module mha.  The query, key and value are already projected
    and split into heads.  The boolean mask must broadcast to
    [batch size, n heads, query len, key len] and is True where attention is allowed.
    Returns [batch size, query len, hid dim].
    """
    dropout_p = mha.dropout if mha.training else 0.0
    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, dropout_p=dropout_p
    )
    batch_size, _, length, _ = out.shape
    return mha.out_proj(out.transpose(1, 2).reshape(batch_size, length, -1))


class EncoderLayer(nn.Module):
    def __init__(self, hid_dim, n_heads, pf_dim, dropout, device):
        super().__init__()

        self.self_attn_layer_norm = nn.LayerNorm(hid_dim)
        self.ff_layer_norm = nn.LayerNorm(hid_dim)
        self.self_attention = EncoderMultiHeadAttentionLayer(
            hid_dim, n_heads, dropout, device
        )
        self.positionwise_feedforward = PositionwiseFeedforwardLayer(
            hid_dim, pf_dim, dropout
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_mask):
        # src = [batch size, src len, hid dim]
        # src_mask = [batch size, src len]

        # self attention
        _src, _ = self.self_attention(src, src, src, src_mask)

        # dropout, residual connection and layer norm
        src = self.self_attn_layer_norm(src + self.dropout(_src))
        # src = [batch size, src len, hid dim]

        # positionwise feedforward
        _src = self.positionwise_feedforward(src)

        # dropout, residual and layer norm
        src = self.ff_layer_norm(src + self.dropout(_src))
        # src = [batch size, src len, hid dim]

        return src


class Encoder(nn.Module):
    def __init__(
        self,
        input_dim,
        hid_dim,
        n_layers,
        n_heads,
        pf_dim,
        dropout,
        device,
        max_length=seq_max_len,
    ):
        super().__init__()

        self.device = device
        self.tok_embedding = nn.Embedding(input_dim, hid_dim)
        self.pos_embedding = nn.Embedding(max_length, hid_dim)
        self.layers = nn.ModuleList(
            [
                EncoderLayer(hid_dim, n_heads, pf_dim, dropout, device)
                for _ in range(n_layers)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([hid_dim])).to(device)

    def forward(self, src, src_mask):
        # src = [batch size, src len]
        # src_mask = [batch size, src len]
        batch_size = src.shape[0]
        src_len = src.shape[1]

        pos = (
            torch.arange(0, src_len).unsqueeze(0).repeat(batch_size, 1).to(self.device)
        )
        # pos = [batch size, src len]

        src = self.dropout(
            (self.tok_embedding(src) * self.scale) + self.pos_embedding(pos)
        )
        # src = [batch size, src len, hid dim]

        for layer in self.layers:
            src = layer(src, src_mask)

        # src = [batch size, src len, hid dim]
        return src


class EncoderMultiHeadAttentionLayer(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout, device):
        super().__init__()

        # Initialize the built-in multi-head attention layer
        self.multihead_attn = nn.MultiheadAttention(
            hid_dim, n_heads, dropout=dropout, batch_first=True
        )

        # Ensure the multi-head attention layer and additional layers are moved to the
        # correct device
        self.device = device
        self.to(device)

    def forward(self, query, key, value, mask):
        # Forward pass through the built-in MultiheadAttention layer
        attn_output, attn_output_weights = self.multihead_attn(
            query, key, value, key_padding_mask=mask
        )

        return attn_output, attn_output_weights

    def project_memory(self, memory):
        """
        Project the encoder output into per-head keys and values for cross-attention.
        The decoder does this once per batch, rather than at every decoding step.
        """
        # memory = [batch size, src len, hid dim]
        mha = self.multihead_attn
        hid_dim = mha.embed_dim
        weight, bias = mha.in_proj_weight, mha.in_proj_bias
        key = F.linear(
            memory, weight[hid_dim : 2 * hid_dim], bias[hid_dim : 2 * hid_dim]
        )
        value = F.linear(memory, weight[2 * hid_dim :], bias[2 * hid_dim :])
        # key, value = [batch size, n heads, src len, head dim]
        return _split_heads(key, mha.num_heads), _split_heads(value, mha.num_heads)

    def attend_memory(self, query, key, value, mask):
        """Cross-attention to keys and values from project_memory."""
        # query = [batch size, trg len, hid dim]
        # mask = [batch size, 1, 1, src len], True where attention is allowed
        mha = self.multihead_attn
        hid_dim = mha.embed_dim
        query = F.linear(
            query, mha.in_proj_weight[:hid_dim], mha.in_proj_bias[:hid_dim]
        )
        return _attend(mha, _split_heads(query, mha.num_heads), key, value, mask)


class DecoderMultiHeadAttentionLayer(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout, device):
        super().__init__()

        # Initialize the built-in multi-head attention layer
        self.multihead_attn = nn.MultiheadAttention(
            hid_dim, n_heads, dropout=dropout, batch_first=True
        )

        # Ensure the multi-head attention layer and additional layers are moved to the
        # correct device
        self.device = device
        self.to(device)

    def forward(self, trg, mask, past_key_value=None):
        """
        Masked self-attention over the new target tokens and any earlier ones.  The
        keys and values are cached after projection, so each token is projected once.
        """
        # trg = [batch size, new len, hid dim]
        # mask = [batch size, 1, new len or 1, total len], True where attention is
        #     allowed
        # past_key_value = (key, value) of the earlier tokens, each
        #     [batch size, n heads, past len, head dim], or None
        mha = self.multihead_attn
        qkv = F.linear(trg, mha.in_proj_weight, mha.in_proj_bias)
        query, key, value = (_split_heads(x, mha.num_heads) for x in qkv.chunk(3, -1))

        if past_key_value is not None:
            past_key, past_value = past_key_value
            key = torch.cat([past_key, key], dim=2)
            value = torch.cat([past_value, value], dim=2)

        return _attend(mha, query, key, value, mask), (key, value)


class PositionwiseFeedforwardLayer(nn.Module):
    def __init__(self, hid_dim, pf_dim, dropout):
        super().__init__()

        self.fc_1 = nn.Linear(hid_dim, pf_dim)
        self.fc_2 = nn.Linear(pf_dim, hid_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x = [batch size, seq len, hid dim]

        x = self.dropout(torch.relu(self.fc_1(x)))
        # x = [batch size, seq len, pf dim]

        x = self.fc_2(x)
        # x = [batch size, seq len, hid dim]

        return x


class DecoderLayer(nn.Module):
    def __init__(self, hid_dim, n_heads, pf_dim, dropout, device):
        super().__init__()

        self.self_attn_layer_norm = nn.LayerNorm(hid_dim)
        self.enc_attn_layer_norm = nn.LayerNorm(hid_dim)
        self.ff_layer_norm = nn.LayerNorm(hid_dim)
        self.self_attention = DecoderMultiHeadAttentionLayer(
            hid_dim, n_heads, dropout, device
        )
        self.encoder_attention = EncoderMultiHeadAttentionLayer(
            hid_dim, n_heads, dropout, device
        )
        self.positionwise_feedforward = PositionwiseFeedforwardLayer(
            hid_dim, pf_dim, dropout
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, trg, self_attn_mask, src_attn_mask, cache):
        # trg = [batch size, new len, hid dim]
        # self_attn_mask, src_attn_mask: see Decoder.forward
        # cache = this layer's DecoderLayerCache, updated in place

        _trg, cache.self_key_value = self.self_attention(
            trg, self_attn_mask, cache.self_key_value
        )
        trg = self.self_attn_layer_norm(trg + self.dropout(_trg))

        _trg = self.encoder_attention.attend_memory(
            trg, cache.enc_key, cache.enc_value, src_attn_mask
        )
        trg = self.enc_attn_layer_norm(trg + self.dropout(_trg))

        _trg = self.positionwise_feedforward(trg)
        trg = self.ff_layer_norm(trg + self.dropout(_trg))

        return trg


@dataclass
class DecoderLayerCache:
    """One decoder layer's keys and values, projected and split into heads."""

    # Cross-attention keys and values from the encoder output, fixed for the batch:
    # [batch size, n heads, src len, head dim]
    enc_key: torch.Tensor
    enc_value: torch.Tensor
    # Self-attention keys and values of the target tokens decoded so far:
    # [batch size, n heads, trg len so far, head dim]
    self_key_value: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass
class DecoderCache:
    """State carried by the decoder from one autoregressive step to the next."""

    layers: list[DecoderLayerCache]
    # [batch size, 1, 1, src len], True where attention is allowed
    src_attn_mask: torch.Tensor
    # Number of target tokens decoded so far, which gives the next position
    length: int = 0


class Decoder(nn.Module):
    def __init__(
        self,
        output_dim,
        hid_dim,
        n_layers,
        n_heads,
        pf_dim,
        dropout,
        device,
        max_length=seq_max_len,
    ):
        super().__init__()

        self.device = device
        self.output_dim = output_dim
        self.tok_embedding = nn.Embedding(output_dim, hid_dim)
        self.pos_embedding = nn.Embedding(max_length, hid_dim)

        self.layers = nn.ModuleList(
            [
                DecoderLayer(hid_dim, n_heads, pf_dim, dropout, device)
                for _ in range(n_layers)
            ]
        )

        self.fc_out = nn.Linear(hid_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([hid_dim])).to(device)

    def forward(
        self, trg, enc_src, trg_pad_mask, trg_causal_mask, src_mask, caches=None
    ):
        """
        Decode the target tokens trg, continuing from caches if given.

        trg = [batch size, new len]: the tokens the decoder has not yet seen; the
            whole target without caches, or typically one token per step with them.
        enc_src = [batch size, src len, hid dim]: the encoder output.
        trg_pad_mask = [batch size, total len]: True at padding, covering the earlier
            tokens as well as the new ones.
        trg_causal_mask: unused, since the causal mask follows from the cache length;
            kept so that callers need not change.
        src_mask = [batch size, src len]: True at padding.
        caches: the DecoderCache returned by the previous step, or None to start.

        Returns the logits, [batch size, new len, output dim], and the DecoderCache to
        pass to the next step.  The first call projects enc_src into each layer's
        cross-attention keys and values, which later calls reuse; each target token's
        self-attention keys and values are likewise projected only once.
        """
        if caches is None:
            caches = DecoderCache(
                layers=[
                    DecoderLayerCache(*layer.encoder_attention.project_memory(enc_src))
                    for layer in self.layers
                ],
                src_attn_mask=~src_mask[:, None, None, :],
            )

        batch_size, new_len = trg.shape
        past_len = caches.length
        total_len = past_len + new_len

        pos = torch.arange(past_len, total_len, device=trg.device)
        pos = pos.unsqueeze(0).expand(batch_size, -1)
        trg = self.dropout(
            (self.tok_embedding(trg) * self.scale) + self.pos_embedding(pos)
        )

        # Attend to tokens that are neither padding nor later in the sequence.
        self_attn_mask = ~trg_pad_mask[:, None, None, :]
        if new_len > 1:
            causal = torch.ones(
                new_len, total_len, dtype=torch.bool, device=trg.device
            ).tril(past_len)
            self_attn_mask = self_attn_mask & causal

        for layer, layer_cache in zip(self.layers, caches.layers, strict=True):
            trg = layer(trg, self_attn_mask, caches.src_attn_mask, layer_cache)

        caches.length = total_len
        output = self.fc_out(trg)
        return output, caches


class S2S(nn.Module):
    def __init__(self, encoder, decoder, src_pad_idx, trg_pad_idx, device):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx
        self.device = device
        self.to(device)

    def make_src_mask(self, src):
        # src = [batch size, src len]

        src_mask = (src == self.src_pad_idx).to(self.device)
        # src_mask = [batch size, src len]

        return src_mask

    def make_trg_mask(self, trg):
        # trg = [batch size, trg len]

        # Create a padding mask of shape [batch size, 1, trg len]
        trg_pad_mask = (trg == self.trg_pad_idx).to(self.device)

        # trg_pad_mask = [batch size, trg len]
        # Adjusting shape for broadcasting by adding an extra dimension for trg_len to
        # match causal_mask
        trg_len = trg.shape[1]

        # Create a subsequence mask of shape [trg len, trg len]
        trg_causal_mask = ~torch.tril(
            torch.ones((trg_len, trg_len), device=self.device)
        ).bool()
        # trg_causal_mask = [trg len, trg len]

        return trg_pad_mask, trg_causal_mask

    def forward(self, src, trg):
        src_mask = self.make_src_mask(src)
        trg_pad_mask, trg_causal_mask = self.make_trg_mask(trg)

        print(f"src_mask.shape = {src_mask.shape}")
        print(f"trg_pad_mask.shape = {trg_pad_mask.shape}")
        print(f"trg_causal_mask.shape = {trg_causal_mask.shape}")

        enc_src = self.encoder(src, src_mask)
        output = self.decoder(trg, enc_src, trg_pad_mask, trg_causal_mask, src_mask)

        return output
