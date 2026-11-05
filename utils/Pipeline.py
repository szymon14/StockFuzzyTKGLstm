"""Walidacja walk-forward i prognoza na kolejny dzień."""
import numpy as np
import pandas as pd
import torch

from utils.DataUtil import build_fold
from utils.Metrics import add_baselines
from utils.Training import train_model, predict


def all_target_dates(instruments):
    dates = set()
    for inst in instruments:
        df = inst.frame
        dates.update(df.index[1:][df["target"].notna().to_numpy()[:-1]])
    return pd.DatetimeIndex(sorted(dates))


def make_folds(instruments, cfg):
    """Foldy z rozszerzającym się oknem treningowym (expanding window):

    |-------- train --------|-- val --|-- test 1 --|
    |------------ train ------------|-- val --|-- test 2 --|
    ...
    """
    dates = all_target_dates(instruments)
    total_test = cfg.n_folds * cfg.test_days
    if len(dates) < total_test + cfg.val_days + cfg.seq_length + 250:
        raise ValueError("Za mało danych na taki podział walk-forward; zmniejsz n_folds/test_days")
    test_dates = dates[-total_test:]
    folds = []
    for k in range(cfg.n_folds):
        chunk = test_dates[k * cfg.test_days:(k + 1) * cfg.test_days]
        start_idx = dates.get_loc(chunk[0])
        folds.append({
            "fold": k + 1,
            "val_start": dates[start_idx - cfg.val_days],
            "test_start": chunk[0],
            "test_end": chunk[-1],
        })
    return folds


def run_walk_forward(cfg, instruments, feature_names, verbose=True):
    """Zwraca (ramka predykcji testowych z benchmarkami, średnie wagi attention po dniach okna)."""
    folds = make_folds(instruments, cfg)
    results = []
    attn_sum, attn_n = None, 0
    for f in folds:
        if verbose:
            print(f"\nFold {f['fold']}/{len(folds)}: val od {f['val_start'].date()}, "
                  f"test {f['test_start'].date()} - {f['test_end'].date()}")
        fold = build_fold(instruments, feature_names, cfg.seq_length,
                          f["val_start"], f["test_start"], f["test_end"])
        model, _ = train_model(cfg, fold, len(instruments), verbose=verbose)
        preds, det = predict(model, fold, fold.test_pos, cfg, return_details=True)
        meta = fold.meta.loc[fold.test_pos].copy()
        meta["pred"] = preds
        meta["fold"] = f["fold"]
        results.append(meta)
        if det["time_attention"] is not None:
            s = det["time_attention"].sum(axis=0)
            attn_sum = s if attn_sum is None else attn_sum + s
            attn_n += len(det["time_attention"])
    df = add_baselines(pd.concat(results).reset_index(drop=True))
    attention = attn_sum / attn_n if attn_sum is not None else None
    return df, attention


def forecast_next(cfg, instruments, feature_names, save_path=None, verbose=True):
    """Trenuje na wszystkich danych (ostatnie val_days jako walidacja) i prognozuje kolejny dzień."""
    dates = all_target_dates(instruments)
    val_start = dates[-cfg.val_days]
    fold = build_fold(instruments, feature_names, cfg.seq_length, val_start)
    model, history = train_model(cfg, fold, len(instruments), verbose=verbose)
    preds = predict(model, fold, fold.forecast_pos, cfg)
    meta = fold.meta.loc[fold.forecast_pos].copy()
    out = pd.DataFrame({
        "ticker": meta["ticker"].to_numpy(),
        "last_date": meta["date"].to_numpy(),
        "last_close": meta["close_t"].to_numpy(),
        "pred_log_ret": preds,
    })
    out["pred_close"] = out["last_close"] * np.exp(out["pred_log_ret"])
    out["direction"] = np.where(out["pred_log_ret"] > 0, "wzrost", "spadek")
    if save_path is not None:
        torch.save({
            "state_dict": model.state_dict(),
            "config": cfg.to_dict(),
            "feature_names": feature_names,
            "tickers": [i.ticker for i in instruments],
            "scalers": fold.scalers,
            "y_std": fold.y_std,
            "history": history,
        }, save_path)
    return out
