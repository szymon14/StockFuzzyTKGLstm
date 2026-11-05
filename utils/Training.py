"""Uczenie z walidacją, early stoppingiem i powtarzalnym seedem."""
import copy
import random

import numpy as np
import torch
import torch.nn as nn

from StockFuzzyTKGLstm import StockFuzzyTKGLstm
from utils.DataUtil import gather_windows


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(cfg):
    if cfg.device != "auto":
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(cfg, input_dim, n_instruments):
    return StockFuzzyTKGLstm(
        input_dim=input_dim, hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers,
        n_fuzzy=cfg.n_fuzzy, n_rules=cfg.n_rules, dropout=cfg.dropout,
        bidirectional=cfg.bidirectional, pooling=cfg.pooling, n_heads=cfg.n_heads,
        n_instruments=n_instruments, emb_dim=cfg.emb_dim,
    )


def _batches(positions, batch_size, shuffle):
    if shuffle:
        positions = positions[np.random.permutation(len(positions))]
    for i in range(0, len(positions), batch_size):
        yield positions[i:i + batch_size]


def _batch_tensors(fold, pos, cfg, device):
    xb = gather_windows(fold.X, pos, cfg.seq_length).to(device)
    pos_t = torch.as_tensor(pos, dtype=torch.long)
    return xb, fold.inst[pos_t].to(device), fold.y[pos_t].to(device)


def evaluate_loss(model, fold, positions, cfg, criterion, device):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for pos in _batches(positions, cfg.batch_size * 4, shuffle=False):
            xb, ib, yb = _batch_tensors(fold, pos, cfg, device)
            total += criterion(model(xb, ib), yb).item() * len(pos)
            n += len(pos)
    return total / max(n, 1)


def train_model(cfg, fold, n_instruments, verbose=True):
    device = get_device(cfg)
    set_seed(cfg.seed)
    model = build_model(cfg, fold.X.shape[1], n_instruments).to(device)
    criterion = nn.HuberLoss(delta=1.0) if cfg.loss == "huber" else nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=max(cfg.patience // 2, 1))

    has_val = len(fold.val_pos) > 0
    best_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0
    history = []
    for epoch in range(cfg.epochs):
        model.train()
        total, n = 0.0, 0
        for pos in _batches(fold.train_pos, cfg.batch_size, shuffle=True):
            xb, ib, yb = _batch_tensors(fold, pos, cfg, device)
            optimizer.zero_grad()
            loss = criterion(model(xb, ib), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.gradient_norm)
            optimizer.step()
            total += loss.item() * len(pos)
            n += len(pos)
        train_loss = total / max(n, 1)  # średnia z całej epoki, nie z ostatniego batcha
        val_loss = evaluate_loss(model, fold, fold.val_pos, cfg, criterion, device) if has_val else train_loss
        scheduler.step(val_loss)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, wait = val_loss, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if verbose and ((epoch + 1) % 5 == 0 or epoch == 0):
            print(f"  epoka {epoch + 1:3d}  train {train_loss:.5f}  val {val_loss:.5f}")
        if wait >= cfg.patience:
            if verbose:
                print(f"  early stopping w epoce {epoch + 1}, najlepsza epoka {best_epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def predict(model, fold, positions, cfg, return_details=False):
    """Predykcja log-zwrotu (już w oryginalnej skali) dla podanych pozycji."""
    device = next(model.parameters()).device
    model.eval()
    preds, time_attn, rules = [], [], []
    with torch.no_grad():
        for pos in _batches(np.asarray(positions), cfg.batch_size * 4, shuffle=False):
            xb, ib, _ = _batch_tensors(fold, pos, cfg, device)
            p, det = model(xb, ib, return_details=True)
            preds.append(p.cpu().numpy())
            rules.append(det["rule_strength"].cpu().numpy())
            if "time_attention" in det:
                time_attn.append(det["time_attention"].cpu().numpy())
    preds = np.concatenate(preds) if preds else np.array([])
    inst = fold.inst[torch.as_tensor(positions, dtype=torch.long)].numpy()
    preds = preds * fold.y_std[inst]
    if not return_details:
        return preds
    details = {"rule_strength": np.concatenate(rules) if rules else None,
               "time_attention": np.concatenate(time_attn) if time_attn else None}
    return preds, details
