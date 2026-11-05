import math

import torch
import torch.nn as nn
import torch.nn.functional as F

POOLING_MODES = ("last", "attention", "self_attention")


def _inv_softplus(y):
    # odwrotność softplus, żeby zainicjalizować sigma na zadaną wartość
    return math.log(math.expm1(y))


class AttentionPooling(nn.Module):
    """Attention pooling (Bahdanau): ważona średnia stanów ze wszystkich kroków okna."""

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, h):  # h: [B, T, D]
        weights = torch.softmax(self.score(h).squeeze(-1), dim=1)   # [B, T], suma = 1
        context = (weights.unsqueeze(-1) * h).sum(dim=1)             # [B, D]
        return context, weights


class SelfAttentionBlock(nn.Module):
    """Blok self-attention (jak w enkoderze transformera) nałożony na wyjścia LSTM.

    Każdy krok okna "patrzy" na wszystkie pozostałe. Kodowanie pozycji nie jest
    potrzebne, bo wyjścia LSTM już niosą informację o kolejności. Maska przyczynowa
    też nie jest potrzebna: całe okno to przeszłość względem przewidywanego dnia.
    """

    def __init__(self, dim, n_heads, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        a, weights = self.attn(h, h, h, need_weights=True, average_attn_weights=True)  # weights: [B, T, T]
        h = self.norm1(h + self.drop(a))
        h = self.norm2(h + self.drop(self.ff(h)))
        return h, weights


class StockFuzzyTKGLstm(nn.Module):
    """Rozmyta sieć Takagi-Sugeno-Kanga sterowana przez LSTM.

    1. Rozmywanie: każda cecha -> n_fuzzy gaussowskich funkcji przynależności.
    2. LSTM (opcjonalnie dwukierunkowy) czyta rozmyte okno + embedding instrumentu.
    3. Podsumowanie okna: ostatni stan / attention pooling / self-attention + pooling.
    4. Siła reguł = softmax(rule_selector(kontekst)).
    5. Następniki TSK PIERWSZEGO rzędu: y_r = a_r . z + b_r, gdzie z = ostatni wektor
       cech + embedding. Dzięki temu wyjście nie jest ograniczone do wypukłej
       kombinacji stałych (jak w TSK zerowego rzędu).
    """

    def __init__(self, input_dim, hidden_dim=128, num_layers=2, n_fuzzy=5, n_rules=16, dropout=0.2,
                 bidirectional=False, pooling="self_attention", n_heads=4, n_instruments=1, emb_dim=8,
                 output_dim=1):
        super().__init__()
        if pooling not in POOLING_MODES:
            raise ValueError(f"pooling musi być jednym z {POOLING_MODES}, jest '{pooling}'")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.n_fuzzy = n_fuzzy
        self.n_rules = n_rules
        self.bidirectional = bidirectional
        self.pooling = pooling
        self.output_dim = output_dim
        self.emb_dim = emb_dim if emb_dim and n_instruments > 0 else 0

        # warstwa rozmywania: wejścia są standaryzowane, więc centra w [-2, 2]
        self.mu = nn.Parameter(torch.linspace(-2, 2, n_fuzzy).repeat(input_dim, 1))
        init_sigma = 4.0 / (n_fuzzy - 1) if n_fuzzy > 1 else 1.0
        # sigma = softplus(raw_sigma) > 0 zawsze
        self.raw_sigma = nn.Parameter(torch.full((input_dim, n_fuzzy), _inv_softplus(init_sigma)))

        self.embedding = nn.Embedding(n_instruments, self.emb_dim) if self.emb_dim else None

        self.lstm = nn.LSTM(
            input_size=input_dim * n_fuzzy + self.emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        d = hidden_dim * (2 if bidirectional else 1)

        self.self_attn = None
        self.attn_pool = None
        if pooling == "self_attention":
            if d % n_heads != 0:
                raise ValueError(f"wymiar {d} musi być podzielny przez n_heads={n_heads}")
            self.self_attn = SelfAttentionBlock(d, n_heads, dropout)
        if pooling in ("attention", "self_attention"):
            self.attn_pool = AttentionPooling(d)

        self.rule_selector = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_rules))

        # następniki TSK pierwszego rzędu
        z_dim = input_dim + self.emb_dim
        self.consequent_weights = nn.Parameter(torch.randn(n_rules, z_dim, output_dim) * 0.01)
        self.consequent_bias = nn.Parameter(torch.zeros(n_rules, output_dim))

    @property
    def sigma(self):
        return F.softplus(self.raw_sigma) + 1e-3

    def fuzzify(self, x):
        # x: [B, T, F] -> [B, T, F * n_fuzzy]
        diff = x.unsqueeze(-1) - self.mu
        fuzzy_out = torch.exp(-0.5 * (diff / self.sigma) ** 2)
        b, t = x.shape[:2]
        return fuzzy_out.reshape(b, t, -1)

    def forward(self, x, inst_id=None, return_details=False):
        b, t, _ = x.shape
        parts = [self.fuzzify(x)]
        emb = None
        if self.embedding is not None:
            if inst_id is None:
                inst_id = torch.zeros(b, dtype=torch.long, device=x.device)
            emb = self.embedding(inst_id)                       # [B, E]
            parts.append(emb.unsqueeze(1).expand(b, t, -1))

        out, (h_n, _) = self.lstm(torch.cat(parts, dim=-1))    # out: [B, T, D]
        details = {}

        if self.pooling == "last":
            # przy BiLSTM bierzemy końcowe stany OBU kierunków ostatniej warstwy,
            # a nie out[:, -1], bo tam kierunek wsteczny widział tylko jeden dzień
            context = torch.cat([h_n[-2], h_n[-1]], dim=-1) if self.bidirectional else h_n[-1]
        else:
            if self.self_attn is not None:
                out, sa_weights = self.self_attn(out)
                details["self_attention"] = sa_weights
            context, time_weights = self.attn_pool(out)
            details["time_attention"] = time_weights

        rule_strength = torch.softmax(self.rule_selector(context), dim=-1)  # [B, R]
        details["rule_strength"] = rule_strength

        z = x[:, -1, :] if emb is None else torch.cat([x[:, -1, :], emb], dim=-1)  # [B, Z]
        rule_out = torch.einsum("bz,rzo->bro", z, self.consequent_weights) + self.consequent_bias  # [B, R, O]
        prediction = (rule_strength.unsqueeze(-1) * rule_out).sum(dim=1)  # [B, O]
        if self.output_dim == 1:
            prediction = prediction.squeeze(-1)

        if return_details:
            return prediction, details
        return prediction
