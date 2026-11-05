"""Konfiguracja eksperymentów: hiperparametry modelu, walidacji i klasy aktywów."""
from dataclasses import dataclass, field, asdict
from typing import Optional

# Klasy aktywów: jeden model na klasę (z embeddingiem instrumentu wewnątrz klasy).
# "context" to instrumenty, które nie są przewidywane, ale ich zwroty są cechami
# wejściowymi (np. indeks dolara dla kruszców, VIX dla akcji).
ASSET_CLASSES = {
    "stocks": {
        "tickers": ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "JPM", "XOM", "JNJ"],
        "context": ["^GSPC", "^VIX", "^TNX"],
    },
    "etf": {
        "tickers": ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "XLE", "XLF"],
        "context": ["^VIX", "^TNX", "DX-Y.NYB"],
    },
    "metals": {
        "tickers": ["GC=F", "SI=F", "PL=F", "HG=F", "GLD", "SLV"],
        "context": ["DX-Y.NYB", "^TNX", "CL=F", "^VIX"],
    },
}

# Zapytania do GDELT dla sentymentu (składnia GDELT DOC API).
NEWS_QUERIES = {
    "AAPL": '"Apple Inc" OR iPhone',
    "MSFT": 'Microsoft',
    "NVDA": 'Nvidia',
    "AMZN": 'Amazon',
    "GOOGL": 'Alphabet OR Google',
    "JPM": '"JPMorgan"',
    "XOM": '"Exxon Mobil" OR ExxonMobil',
    "JNJ": '"Johnson & Johnson"',
    "SPY": '"S&P 500"',
    "QQQ": 'Nasdaq',
    "IWM": '"Russell 2000"',
    "EFA": '"European stocks" OR "Japanese stocks"',
    "EEM": '"emerging markets"',
    "TLT": '"Treasury yields"',
    "XLE": '"oil stocks" OR "energy stocks"',
    "XLF": '"bank stocks"',
    "GC=F": '"gold price" OR "gold prices"',
    "GLD": '"gold price" OR "gold prices"',
    "SI=F": '"silver price" OR "silver prices"',
    "SLV": '"silver price" OR "silver prices"',
    "PL=F": 'platinum',
    "HG=F": '"copper price" OR "copper prices"',
}


@dataclass
class Config:
    # dane
    asset_class: str = "stocks"
    tickers: Optional[list] = None          # nadpisuje listę z ASSET_CLASSES
    context: Optional[list] = None
    period: str = "10y"                     # 10 lat, bo SMA200 "zjada" pierwsze ~200 dni
    use_sentiment: bool = False
    synthetic: bool = False                 # dane syntetyczne (testy bez internetu)
    offline: bool = False                   # tylko cache, bez pobierania

    # model
    seq_length: int = 60
    hidden_dim: int = 128
    num_layers: int = 2
    n_fuzzy: int = 5
    n_rules: int = 16
    dropout: float = 0.2
    bidirectional: bool = False
    pooling: str = "self_attention"         # "last" | "attention" | "self_attention"
    n_heads: int = 4
    emb_dim: int = 8                        # embedding instrumentu (0 = wyłączony)

    # uczenie
    batch_size: int = 128
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-4
    gradient_norm: float = 0.5
    patience: int = 10                      # early stopping
    loss: str = "huber"                     # "huber" | "mse"
    seed: int = 42
    device: str = "auto"

    # walidacja walk-forward
    n_folds: int = 4
    test_days: int = 126                    # ~pół roku sesji na fold testowy
    val_days: int = 126                     # okno walidacyjne (early stopping) przed testem

    # ewaluacja
    cost_bps: float = 5.0                   # koszt transakcyjny w punktach bazowych

    extra: dict = field(default_factory=dict)

    def resolved_tickers(self):
        return self.tickers or ASSET_CLASSES[self.asset_class]["tickers"]

    def resolved_context(self):
        if self.context is not None:
            return self.context
        return ASSET_CLASSES.get(self.asset_class, {}).get("context", [])

    def to_dict(self):
        return asdict(self)
