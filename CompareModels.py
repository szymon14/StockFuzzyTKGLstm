"""Porównanie wariantów architektury na tej samej walidacji walk-forward:
pooling (last / attention / self_attention) x LSTM jedno- / dwukierunkowy.

    python CompareModels.py --asset-class stocks
    python CompareModels.py --synthetic --quick
"""
import copy

import matplotlib
import pandas as pd

matplotlib.use("Agg")

from StockPrediction import parse_args, config_from_args, OUTPUT_DIR  # noqa: E402
from utils.DataUtil import load_instruments  # noqa: E402
from utils.Metrics import metrics_table, BASELINES  # noqa: E402
from utils.Pipeline import run_walk_forward  # noqa: E402

VARIANTS = [(pooling, bi) for pooling in ("last", "attention", "self_attention") for bi in (False, True)]


def main(argv=None):
    a = parse_args(argv)
    base = config_from_args(a)
    instruments, feature_names = load_instruments(base)

    rows = []
    baseline_df = None
    for pooling, bi in VARIANTS:
        cfg = copy.deepcopy(base)
        cfg.pooling, cfg.bidirectional = pooling, bi
        name = f"{pooling}{' + BiLSTM' if bi else ''}"
        print(f"\n##### {name} #####")
        df, _ = run_walk_forward(cfg, instruments, feature_names, verbose=False)
        m = metrics_table(df, ["pred"], cfg.cost_bps).iloc[0].to_dict()
        m["model"] = name
        rows.append(m)
        print({k: round(v, 4) for k, v in m.items() if isinstance(v, float)})
        baseline_df = df

    baselines = metrics_table(baseline_df, list(BASELINES), base.cost_bps)
    table = pd.concat([pd.DataFrame(rows), baselines], ignore_index=True).drop(columns=["ticker"])
    pd.set_option("display.width", 200)
    print("\n=== Porównanie (out-of-sample, walk-forward) ===")
    print(table.round(4).to_string(index=False))
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"compare_{base.asset_class if not base.tickers else 'custom'}.csv"
    table.to_csv(path, index=False)
    print(f"Zapisano: {path}")


if __name__ == "__main__":
    main()
