import torch
import torch.nn as nn
import math

# --- Scaled Dot-Product Attention implemented from scratch ---
class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout) if dropout>0 else nn.Identity()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, Q, K, V, mask=None):
        # Q, K, V: (B, H, S, D)
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = self.softmax(scores)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V)
        return out, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = self.d_k
        self.w_q = nn.Linear(d_model, num_heads*self.d_k, bias=False)
        self.w_k = nn.Linear(d_model, num_heads*self.d_k, bias=False)
        self.w_v = nn.Linear(d_model, num_heads*self.d_v, bias=False)
        self.fc = nn.Linear(num_heads*self.d_v, d_model)
        self.attn = ScaledDotProductAttention(dropout)
        self.layernorm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # x: (B, S, D)
        B, S, D = x.size()
        Q = self.w_q(x).view(B, S, self.num_heads, self.d_k).transpose(1,2)
        K = self.w_k(x).view(B, S, self.num_heads, self.d_k).transpose(1,2)
        V = self.w_v(x).view(B, S, self.num_heads, self.d_v).transpose(1,2)
        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)
        out, attn = self.attn(Q, K, V, mask=mask)
        out = out.transpose(1,2).contiguous().view(B, S, -1)
        out = self.fc(out)
        out = self.dropout(out)
        out = self.layernorm(x + out)
        return out, attn

class PositionwiseFFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.layernorm = nn.LayerNorm(d_model)

    def forward(self, x):
        out = self.net(x)
        return self.layernorm(x + out)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=10000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (B, S, D)
        S = x.size(1)
        return x + self.pe[:S].unsqueeze(0)

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, heads, d_ff, dropout=0.1):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, heads, dropout)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)

    def forward(self, x, mask=None):
        x, attn = self.mha(x, mask=mask)
        x = self.ffn(x)
        return x, attn

class TransformerEncoder(nn.Module):
    def __init__(self, num_layers, d_model, heads, d_ff, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([TransformerEncoderLayer(d_model, heads, d_ff, dropout) for _ in range(num_layers)])

    def forward(self, x, mask=None):
        attns = []
        for layer in self.layers:
            x, attn = layer(x, mask=mask)
            attns.append(attn)
        return x, attns

class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim=1, d_model=128, num_layers=3, heads=4, d_ff=512, dropout=0.1, horizon=24):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        self.encoder = TransformerEncoder(num_layers, d_model, heads, d_ff, dropout)
        self.horizon = horizon
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.ReLU(),
            nn.Linear(d_model//2, horizon)
        )

    def forward(self, x, mask=None):
        # x: (B, S) or (B, S, input_dim)
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        x = self.input_proj(x)
        x = self.pos_enc(x)
        enc, attns = self.encoder(x, mask=mask)
        # pool representation (use last token or mean)
        rep = enc.mean(dim=1)
        out = self.output_head(rep)  # (B, horizon)
        return out, attns
