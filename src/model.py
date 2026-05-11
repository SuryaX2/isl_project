import math

import torch
import torch.nn as nn


class ISLKeypointTransformer(nn.Module):
    """
    Pure Transformer classifier over MediaPipe hand keypoint sequences.

    Input : (B, T, 126)  — T frames of 126-dim keypoint vectors
                           [0:63]  = right hand (21 landmarks × x,y,z)
                           [63:126] = left hand  (21 landmarks × x,y,z)
    Output: (B, num_classes)

    Pipeline
    --------
    1. Linear projection: 126 → embed_dim (256)
    2. [CLS] token prepended
    3. Sinusoidal positional encoding added
    4. 4-layer TransformerEncoder (pre-norm, nhead=4, FFN=512)
    5. CLS output → LayerNorm → Dropout → Linear(num_classes)

    Why no CNN:
      Input is already structured keypoint coordinates, not pixels.
      A Transformer over the time dimension directly learns which finger
      angles and relative positions matter for each sign.
      Total params: ~500K vs 6M for the CNN+Transformer. Trains in seconds.
    """

    def __init__(
        self,
        num_classes: int = 36,
        num_frames: int = 8,
        input_dim: int = 126,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        ffn_dim: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # Project raw keypoint vector into embedding space
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # Sinusoidal positional encoding — fixed, not learned
        self.register_buffer(
            "pos_enc",
            self._build_pos_enc(num_frames + 1, embed_dim),  # +1 for CLS
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-norm: more stable, better gradient flow
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    @staticmethod
    def _build_pos_enc(seq_len: int, d_model: int) -> torch.Tensor:
        pos = torch.arange(seq_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(1, seq_len, d_model)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div[: d_model // 2])
        return pe  # (1, seq_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 126)
        B, T, _ = x.shape

        tokens = self.input_proj(x)  # (B, T, embed_dim)

        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        tokens = torch.cat([cls, tokens], dim=1)  # (B, T+1, embed_dim)
        tokens = tokens + self.pos_enc[:, : T + 1, :]

        tokens = self.transformer(tokens)  # (B, T+1, embed_dim)
        cls_out = self.norm(tokens[:, 0])  # (B, embed_dim)
        return self.head(cls_out)  # (B, num_classes)


def build_model(
    num_classes: int = 36,
    num_frames: int = 8,
    input_dim: int = 152,
    dropout: float = 0.3,
) -> ISLKeypointTransformer:
    return ISLKeypointTransformer(
        num_classes=num_classes,
        num_frames=num_frames,
        input_dim=input_dim,
        dropout=dropout,
    )
