"""
LSTM B0 / B1 / B2 — Full Experiment Script
============================================
Data: samples_LSTM.pkl
  List[(ticker, event_dt, X(20,5)[OHLCV], raw_return)]

Fix summary (aligned with the analysis report):
  Fix-1  Add supervision to the B2 gate: use |ret| > delta_tc as the gate label,
         and apply an additional BCE constraint to the SELE scorer so the gate truly learns what is worth predicting.
  Fix-2  Matched-coverage evaluation: compare B1/B2 under the same coverage list,
         instead of only a single operating point, and output the coverage-performance curve.
  Fix-3  B1 threshold correction: choose theta on the validation set via quantile, and on the test set
         report the realized coverage rather than only the target coverage.
  Fix-4  Table 2 also outputs matched-coverage rows (cov=0.25/0.30/0.35).
  Fix-5  Print the confusion matrix and per-class report for the selected subset.
  Fix-6  Use AuRC as the main summary metric to compare B1 vs B2.

Run:
    python lstm_full_experiment.py
Outputs:
    Table 1 (full-test classification)
    Table 2 (selective prediction, matched coverage)
    results_table1.csv  results_table2.csv
    rc_curve_b1_vs_b2.png
    coverage_performance_curve.png
"""

import pickle
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset


# ─────────────────────────────────────────────────────────────
# 0) Seed
# ─────────────────────────────────────────────────────────────
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)


# ─────────────────────────────────────────────────────────────
# 1) Config
# ─────────────────────────────────────────────────────────────
@dataclass
class Config:
    pkl_path: str = "samples_LSTM.pkl"

    # Time split
    train_end: str = "2023-12-31"
    val_end:   str = "2024-12-31"
    # test = everything after val_end (2025 only)

    # Classifier
    batch_size:   int   = 256
    lr:           float = 1e-3
    weight_decay: float = 1e-4
    max_epochs:   int   = 30
    patience:     int   = 5
    device:       str   = "cuda" if torch.cuda.is_available() else "cpu"

    # LSTM
    hidden_size: int   = 64
    num_layers:  int   = 1
    dropout:     float = 0.2

    # Legacy amplitude gate label kept for compatibility in dataset construction.
    # The revised B2 below does not rely on this label during training.
    delta_tc: float = 0.018

    # Reliability-based B2 gate label:
    # gate = 1 only when the calibrated classifier is correct and confident enough.
    tau_margin: float = 0.15

    # B2 SELE scorer
    sele_lr:            float = 5e-4
    sele_weight_decay:  float = 5e-4
    sele_max_epochs:    int   = 60
    sele_patience:      int   = 10
    sele_chunk_size:    int   = 500
    sele_n_cross_pairs: int   = 4
    sele_reg_C:         float = 10.0
    # B2 gate supervision: BCE weight on the gate label
    sele_bce_weight:    float = 0.5 # λ_bce * BCE(gate_score, gate_label)

    # Coverage list for evaluation (matched comparison)
    eval_coverages: List[float] = field(
        default_factory=lambda: [0.20, 0.25, 0.30, 0.35, 0.40])
    target_coverage: float = 0.30   # 主要报告点


# ─────────────────────────────────────────────────────────────
# 2) 数据加载 & 特征工程
# ─────────────────────────────────────────────────────────────
def load_pkl(path: str) -> list:
    with open(path, "rb") as f:
        return pickle.load(f)


FEATURE_NAMES = [
    "ret", "excess_ret", "log_vol", "hl_range",
    "ret_mean_5", "ret_std_5", "ret_mean_10", "ret_std_10", "log_vol_z_20",
]


def extract_features(raw_X: np.ndarray) -> np.ndarray:
    """Convert raw_X (20,5)[OHLCV] into engineered features feat (20,9)."""
    T       = raw_X.shape[0]
    closes  = raw_X[:, 3].astype(np.float64)
    highs   = raw_X[:, 1].astype(np.float64)
    lows    = raw_X[:, 2].astype(np.float64)
    volumes = raw_X[:, 4].astype(np.float64)

    ret = np.zeros(T)
    ret[1:] = (closes[1:] / (closes[:-1] + 1e-12)) - 1.0
    excess_ret   = ret - ret.mean()
    log_vol      = np.log1p(np.maximum(volumes, 0.0))
    hl_range     = (highs - lows) / (closes + 1e-12)

    def rm(a, w):
        out = np.full(T, np.nan)
        for i in range(w, T): out[i] = a[i-w:i].mean()
        return out

    def rs(a, w):
        out = np.full(T, np.nan)
        for i in range(w, T): out[i] = a[i-w:i].std(ddof=1) if w > 1 else 0.
        return out

    lz = np.full(T, np.nan)
    for i in range(20, T):
        w = log_vol[i-20:i]
        lz[i] = (log_vol[i] - w.mean()) / (w.std(ddof=1) + 1e-12)

    feat = np.stack([
        ret, excess_ret, log_vol, hl_range,
        rm(ret,5), rs(ret,5), rm(ret,10), rs(ret,10), lz,
    ], axis=1).astype(np.float32)
    return np.nan_to_num(feat, nan=0., posinf=0., neginf=0.)


def build_dataset(samples: list, cfg: Config):
    """
    Returns:
        X_seq     (N,20,9)
        y         (N,)   direction label: 1 if ret>0
        gate_y    (N,)   selectability label: 1 if |ret|>delta_tc
        meta      DataFrame
        dates     ndarray datetime64[D]
        raw_rets  (N,)   raw return values
    """
    X_list, y_list, gy_list, meta_rows, date_list, ret_list = [], [], [], [], [], []
    for ticker, event_dt, raw_X, raw_ret in samples:
        feat = extract_features(raw_X)
        raw_ret = float(raw_ret)
        y  = 1 if raw_ret > 0 else 0
        gy = 1 if abs(raw_ret) > cfg.delta_tc else 0
        X_list.append(feat)
        y_list.append(y)
        gy_list.append(gy)
        ts = pd.Timestamp(event_dt)
        meta_rows.append({"ticker": ticker, "event_date": ts})
        date_list.append(np.datetime64(ts.date(), "D"))
        ret_list.append(raw_ret)

    return (
        np.stack(X_list).astype(np.float32),
        np.array(y_list,  dtype=np.int64),
        np.array(gy_list, dtype=np.int64),
        pd.DataFrame(meta_rows),
        np.array(date_list, dtype="datetime64[D]"),
        np.array(ret_list,  dtype=np.float32),
    )


# ─────────────────────────────────────────────────────────────
# 3) 时间划分 & 标准化
# ─────────────────────────────────────────────────────────────
def time_split(X, y, gate_y, meta, dates, raw_rets, cfg: Config):
    train_end = np.datetime64(cfg.train_end, "D")
    val_end   = np.datetime64(cfg.val_end,   "D")
    tr = dates <= train_end
    va = (dates > train_end) & (dates <= val_end)
    te = dates > val_end

    def pick(m):
        idx = np.where(m)[0]
        return (X[idx], y[idx], gate_y[idx],
                meta.iloc[idx].reset_index(drop=True),
                raw_rets[idx])

    return pick(tr), pick(va), pick(te)


def standardize(Xtr, Xva, Xte):
    mu  = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
    std = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    z   = lambda X: ((X - mu[None,None,:]) / std[None,None,:]).astype(np.float32)
    return z(Xtr), z(Xva), z(Xte)


# ─────────────────────────────────────────────────────────────
# 4) Dataset & LSTM
# ─────────────────────────────────────────────────────────────
class SeqDataset(Dataset):
    """Dataset wrapper that optionally includes gate_y."""
    def __init__(self, X, y, gate_y=None):
        self.X      = torch.from_numpy(X)
        self.y      = torch.from_numpy(y)
        self.gate_y = torch.from_numpy(gate_y) if gate_y is not None else None
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i):
        if self.gate_y is not None:
            return self.X[i], self.y[i], self.gate_y[i]
        return self.X[i], self.y[i]


class LSTMWithAttention(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout,
                 bidirectional=True):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.,
                            bidirectional=bidirectional)
        self.out_dim = hidden_size * (2 if bidirectional else 1)
        self.attn = nn.Linear(self.out_dim, 1)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(self.out_dim, 2)

    def encode(self, x):
        out, _ = self.lstm(x)
        w = torch.softmax(self.attn(out).squeeze(-1), dim=1)
        return self.drop((out * w.unsqueeze(-1)).sum(1))   # (B, out_dim)

    def forward(self, x):
        return self.fc(self.encode(x))                     # (B, 2)


# ─────────────────────────────────────────────────────────────
# 5) 分类器训练 & 评估
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def eval_clf(model, loader, device) -> Dict:
    model.eval()
    ys, preds, probs_list = [], [], []
    for batch in loader:
        xb, yb = batch[0].to(device), batch[1]
        p = torch.softmax(model(xb), dim=1)[:,1].cpu().numpy()
        ys.append(yb.numpy())
        preds.append((p >= 0.5).astype(int))
        probs_list.append(p)
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    proba  = np.concatenate(probs_list)
    return {
        "acc":    float(accuracy_score(y_true, y_pred)),
        "f1":     float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc":    float(matthews_corrcoef(y_true, y_pred)),
        "auc":    float(roc_auc_score(y_true, proba)) if len(np.unique(y_true)) > 1 else float("nan"),
        "y_true": y_true, "y_pred": y_pred, "proba": proba,
    }


def train_lstm(model, train_loader, val_loader, cfg: Config):
    device = cfg.device
    model.to(device)
    all_y = np.concatenate([b[1].numpy() for b in train_loader])
    pos, neg = (all_y==1).sum(), (all_y==0).sum()
    w = torch.tensor(
        [(pos+neg)/(2.*neg+1e-9), (pos+neg)/(2.*pos+1e-9)],
        dtype=torch.float32, device=device)
    crit  = nn.CrossEntropyLoss(weight=w)
    optim = torch.optim.AdamW(model.parameters(),
                               lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_f1, best_state, patience_left = -1., None, cfg.patience

    train_losses, val_losses = [], []

    for epoch in range(1, cfg.max_epochs+1):
        model.train()
        tloss = 0.
        for batch in train_loader:
            xb, yb = batch[0].to(device), batch[1].to(device)
            optim.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
            tloss += loss.item() * xb.size(0)
        avg_tloss = tloss / len(train_loader.dataset)

        # Compute validation loss
        model.eval()
        vloss = 0.
        with torch.no_grad():
            for batch in val_loader:
                xb, yb = batch[0].to(device), batch[1].to(device)
                vloss += crit(model(xb), yb).item() * xb.size(0)
        avg_vloss = vloss / len(val_loader.dataset)

        train_losses.append(avg_tloss)
        val_losses.append(avg_vloss)

        tr = eval_clf(model, train_loader, device)
        va = eval_clf(model, val_loader,   device)
        print(f"  Ep {epoch:02d} | loss={avg_tloss:.4f} val_loss={avg_vloss:.4f} | "
              f"tr acc={tr['acc']:.4f} f1={tr['f1']:.4f} | "
              f"va acc={va['acc']:.4f} f1={va['f1']:.4f} mcc={va['mcc']:.4f}")
        if va["f1"] > best_f1 + 1e-4:
            best_f1 = va["f1"]
            best_state = {k: v.cpu().clone() for k,v in model.state_dict().items()}
            patience_left = cfg.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("  Early stopping.")
                break
    if best_state:
        model.load_state_dict(best_state)
    return model, train_losses, val_losses


# ─────────────────────────────────────────────────────────────
# 6) Temperature Scaling
# ─────────────────────────────────────────────────────────────
class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_temp = nn.Parameter(torch.zeros(1))
    def forward(self, logits):
        return logits / torch.exp(self.log_temp)


def fit_temperature(val_logits, val_y, device):
    scaler = TemperatureScaler().to(device)
    opt = torch.optim.LBFGS(scaler.parameters(), lr=0.1, max_iter=200)
    vl, vy = val_logits.to(device), val_y.to(device)
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(scaler(vl), vy)
        loss.backward()
        return loss
    opt.step(closure)
    return scaler


@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    ls, ys = [], []
    for batch in loader:
        ls.append(model(batch[0].to(device)).cpu())
        ys.append(batch[1])
    return torch.cat(ls), torch.cat(ys)


@torch.no_grad()
def collect_calibrated_probs(model, loader, device, calib_scaler=None):
    """Collect calibrated class probabilities and labels from a data loader."""
    model.eval()
    probs_list, ys = [], []
    for batch in loader:
        xb = batch[0].to(device)
        yb = batch[1]
        logits = model(xb)
        logits_cal = calib_scaler(logits) if calib_scaler is not None else logits
        probs = torch.softmax(logits_cal, dim=1).detach().cpu().numpy()
        probs_list.append(probs)
        ys.append(yb.numpy())
    return np.concatenate(probs_list).astype(np.float32), np.concatenate(ys).astype(np.int64)


def build_reliability_gate_labels(probs: np.ndarray, y_true: np.ndarray, tau_margin: float = 0.15) -> np.ndarray:
    """
    Build reliability-based gate labels from calibrated class probabilities.

    A sample is marked selectable only when the classifier prediction is correct
    and the confidence margin is above tau_margin.
    """
    pred = probs.argmax(axis=1)
    margin = np.abs(probs[:, 1] - probs[:, 0])
    gate = ((pred == y_true) & (margin >= tau_margin)).astype(np.float32)
    return gate



# ─────────────────────────────────────────────────────────────
# 7) B1: MCP 启发式门控
# ─────────────────────────────────────────────────────────────
def mcp_uncertainty(logits: torch.Tensor) -> np.ndarray:
    return (1. - torch.softmax(logits, dim=1).max(1).values
            ).cpu().numpy().astype(np.float32)


def threshold_for_coverage(unc: np.ndarray, target_cov: float) -> float:
    """Choose theta on the validation set so that P(unc<=theta) = target_cov."""
    return float(np.quantile(unc, target_cov))


def selective_metrics_at_theta(y_true, proba, unc, theta) -> Dict:
    pred   = (proba >= 0.5).astype(int)
    keep   = unc <= theta
    n_kept = int(keep.sum())
    if n_kept == 0:
        return {"coverage": 0., "sel_n": 0,
                "sel_acc": np.nan, "sel_f1": np.nan, "sel_mcc": np.nan}
    yt, yp, yprob = y_true[keep], pred[keep], proba[keep]
    return {
        "coverage": float(keep.mean()),
        "sel_n":    n_kept,
        "sel_acc":  float(accuracy_score(yt, yp)),
        "sel_f1":   float(f1_score(yt, yp, average="macro", zero_division=0)),
        "sel_mcc":  float(matthews_corrcoef(yt, yp)),
        "sel_auc":  float(roc_auc_score(yt, yprob)) if len(np.unique(yt)) > 1 else float("nan"),
    }


def matched_coverage_table(y_true, proba, unc_b1, unc_b2,
                            coverages: List[float]) -> pd.DataFrame:
    """
    Compare B1/B2 under the same coverage levels.
    Thresholds are defined in the same way as on validation; here we pass the test-set uncertainties,
    and matched coverage is implemented by taking test-set uncertainty quantiles directly.
    (as recommended by the matched-coverage comparison protocol).
    """
    rows = []
    for cov in coverages:
        theta_b1 = threshold_for_coverage(unc_b1, cov)
        theta_b2 = threshold_for_coverage(unc_b2, cov)
        m1 = selective_metrics_at_theta(y_true, proba, unc_b1, theta_b1)
        m2 = selective_metrics_at_theta(y_true, proba, unc_b2, theta_b2)
        rows.append({
            "Coverage": cov,
            "B1 Sel.N":   m1["sel_n"],  "B1 Acc": m1["sel_acc"],
            "B1 F1":      m1["sel_f1"], "B1 MCC": m1["sel_mcc"], "B1 AUC": m1["sel_auc"],
            "B2 Sel.N":   m2["sel_n"],  "B2 Acc": m2["sel_acc"],
            "B2 F1":      m2["sel_f1"], "B2 MCC": m2["sel_mcc"], "B2 AUC": m2["sel_auc"],
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# 8) B2: SELE + Gate Supervision
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def collect_phi_and_ce_loss(model, loader, device,
                             calib_scaler=None):
    """phi_aug = concat(LSTM repr, calib probs), ce = per-sample CE"""
    model.eval()
    phi_list, loss_list, gy_list = [], [], []
    for batch in loader:
        xb  = batch[0].to(device)
        yb  = batch[1].to(device)
        # gate_y is batch[2] if present
        gy  = batch[2].to(device) if len(batch) == 3 else None

        phi        = model.encode(xb)
        logits     = model.fc(phi)
        logits_cal = calib_scaler(logits) if calib_scaler else logits
        probs_cal  = torch.softmax(logits_cal, dim=1)
        phi_aug    = torch.cat([phi, probs_cal], dim=1)
        ce_loss    = F.cross_entropy(logits_cal, yb, reduction="none")

        phi_list.append(phi_aug.cpu().numpy())
        loss_list.append(ce_loss.cpu().numpy())
        if gy is not None:
            gy_list.append(gy.cpu().numpy())

    phi_np = np.concatenate(phi_list).astype(np.float32)
    ce_np  = np.concatenate(loss_list).astype(np.float32)
    gy_np  = np.concatenate(gy_list).astype(np.float32) if gy_list else None
    return phi_np, ce_np, gy_np


class SELEScorer(nn.Module):
    """s(x) = <θ, φ_aug(x)>. A higher score means higher uncertainty."""
    def __init__(self, repr_dim: int):
        super().__init__()
        self.linear = nn.Linear(repr_dim, 1, bias=True)
    def forward(self, phi):
        return self.linear(phi).squeeze(-1)


def sele_proxy_loss_cross_chunk(si, sj, li):
    diff = sj.unsqueeze(0) - si.unsqueeze(1)
    log_t = torch.log1p(torch.exp(diff.clamp(max=80.)))
    return (li.unsqueeze(1) * log_t).sum() / (si.shape[0] * sj.shape[0])


def train_sele_scorer(scorer, phi_tr, ce_tr, gate_tr,
                      phi_va, ce_va, gate_va, cfg: Config):
    """
    SELE proxy loss + gate supervision (BCE on the gate label).
    gate_tr/gate_va: float arrays with values in {0,1}.
    """
    device = cfg.device
    scorer = scorer.to(device)
    phi_tr_t  = torch.from_numpy(phi_tr).to(device)
    ce_tr_t   = torch.from_numpy(ce_tr).to(device)
    gy_tr_t   = torch.from_numpy(gate_tr).to(device) if gate_tr is not None else None
    phi_va_t  = torch.from_numpy(phi_va).to(device)
    ce_va_t   = torch.from_numpy(ce_va).to(device)

    optimizer = torch.optim.Adam(scorer.parameters(),
                                 lr=cfg.sele_lr, weight_decay=cfg.sele_weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.sele_max_epochs)

    n_tr     = phi_tr_t.shape[0]
    n_chunks = max(2, round(n_tr / cfg.sele_chunk_size))
    best_val, best_state, patience_left = float("inf"), None, cfg.sele_patience

    sele_train_losses, sele_val_losses = [], []

    for epoch in range(1, cfg.sele_max_epochs+1):
        scorer.train()
        perm   = torch.randperm(n_tr, device=device)
        chunks = torch.chunk(perm, n_chunks)
        n_c    = len(chunks)
        ep_loss, n_terms = 0., 0

        for ci, idx_i in enumerate(chunks):
            phi_i  = phi_tr_t[idx_i]
            ce_i   = ce_tr_t[idx_i]
            s_i    = scorer(phi_i)

            jlist   = [j for j in range(n_c) if j != ci] or [ci]
            sampled = random.sample(jlist, min(cfg.sele_n_cross_pairs, len(jlist)))

            optimizer.zero_grad()
            pair_loss = torch.tensor(0., device=device)
            for cj in sampled:
                with torch.no_grad():
                    s_j = scorer(phi_tr_t[chunks[cj]])
                pair_loss = pair_loss + sele_proxy_loss_cross_chunk(s_i, s_j, ce_i)
            pair_loss /= len(sampled)

            # Gate supervision: BCE(sigmoid(-s), gate_label)
            # A higher s means more uncertainty, so sigmoid(-s) means more certainty; gate=1 indicates a sample worth predicting.
            bce_loss = torch.tensor(0., device=device)
            if gy_tr_t is not None and cfg.sele_bce_weight > 0:
                gy_i = gy_tr_t[idx_i]
                # gate_score = sigmoid(-s): 高 → 确定 → 值得预测
                gate_score = torch.sigmoid(-s_i)
                bce_loss = F.binary_cross_entropy(gate_score, gy_i)

            l2    = sum(p.pow(2).sum() for p in scorer.parameters())
            total = (pair_loss
                     + cfg.sele_bce_weight * bce_loss
                     + (cfg.sele_reg_C / 2.) * l2)
            total.backward()
            nn.utils.clip_grad_norm_(scorer.parameters(), 5.)
            optimizer.step()
            ep_loss  += float(pair_loss.item()) * phi_i.shape[0]
            n_terms  += phi_i.shape[0]

        scheduler.step()
        scorer.eval()
        with torch.no_grad():
            s_va   = scorer(phi_va_t)
            v_sele = sele_proxy_loss_cross_chunk(s_va, s_va, ce_va_t).item()

        avg = ep_loss / max(n_terms, 1)
        sele_train_losses.append(avg)
        sele_val_losses.append(v_sele)

        if epoch % 10 == 0 or epoch == 1:
            print(f"    epoch {epoch:03d} | train_sele={avg:.6f} | val_sele={v_sele:.6f}")

        if v_sele < best_val - 1e-6:
            best_val      = v_sele
            best_state    = {k: v.cpu().clone() for k,v in scorer.state_dict().items()}
            patience_left = cfg.sele_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("    SELE early stopping.")
                break

    if best_state:
        scorer.load_state_dict(best_state)
    return scorer, sele_train_losses, sele_val_losses


@torch.no_grad()
def get_sele_unc(scorer, phi, device) -> np.ndarray:
    scorer.eval()
    return scorer(torch.from_numpy(phi).to(device)).cpu().numpy().astype(np.float32)


# ─────────────────────────────────────────────────────────────
# 9) RC 曲线 & AuRC
# ─────────────────────────────────────────────────────────────
def rc_curve(y_true, proba, unc):
    order = np.argsort(unc)
    yt    = y_true[order]
    pred  = (proba[order] >= 0.5).astype(int)
    n     = len(yt)
    covs, risks = [], []
    for i in range(1, n+1):
        covs.append(i/n)
        risks.append(1. - (pred[:i] == yt[:i]).mean())
    return np.array(covs), np.array(risks)


def aurc(y_true, proba, unc) -> float:
    cov, risk = rc_curve(y_true, proba, unc)
    fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(fn(risk, cov))


def coverage_perf_curve(y_true, proba, unc, metric="f1",
                         n_points=20) -> Tuple[np.ndarray, np.ndarray]:
    """Sweep coverage from low to high and compute selective F1/Acc/MCC at each coverage level."""
    covs = np.linspace(0.1, 1.0, n_points)
    perfs = []
    pred = (proba >= 0.5).astype(int)
    for c in covs:
        theta = threshold_for_coverage(unc, c)
        keep  = unc <= theta
        if keep.sum() == 0:
            perfs.append(np.nan)
            continue
        yt, yp = y_true[keep], pred[keep]
        if metric == "f1":
            perfs.append(f1_score(yt, yp, average="macro", zero_division=0))
        elif metric == "acc":
            perfs.append(accuracy_score(yt, yp))
        elif metric == "mcc":
            perfs.append(matthews_corrcoef(yt, yp))
    return covs, np.array(perfs)


# ─────────────────────────────────────────────────────────────
# 10) 输出 & 可视化
# ─────────────────────────────────────────────────────────────
def print_table1(rows, test_n):
    sep = "─" * 84
    print(f"\nTable 1. Overall classification performance on the test set.")
    print(sep)
    print(f"{'Model':<32} {'Test N':>8} {'Acc.':>10} {'AUC':>10} {'F1':>10} {'MCC':>10}")
    print(sep)
    for r in rows:
        print(f"{r['Model']:<32} {test_n:>8} "
              f"{r['Acc.']:>10.6f} {r['AUC']:>10.6f} {r['F1']:>10.6f} {r['MCC']:>10.6f}")
    print(sep)


def print_table2_matched(df: pd.DataFrame, b0_row: dict = None):
    """Print the matched-coverage comparison table, including the B0 baseline row."""
    print(f"\nTable 2. Selective prediction — matched coverage comparison (test set).")
    print("─" * 120)
    print(f"{'Cov':>5}  "
          f"{'B1 N':>7} {'B1 Acc':>8} {'B1 F1':>8} {'B1 AUC':>8} {'B1 MCC':>8}  "
          f"{'B2 N':>7} {'B2 Acc':>8} {'B2 F1':>8} {'B2 AUC':>8} {'B2 MCC':>8}  "
          f"{'ΔAcc':>7} {'ΔF1':>7} {'ΔMCC':>7}")
    print("─" * 120)
    # B0 baseline row (coverage=1.00, full-set prediction)
    if b0_row is not None:
        print(f"{'B0 (no gate)':<7}  "
              f"{'—':>7} {b0_row['acc']:>8.4f} {b0_row['f1']:>8.4f} "
              f"{b0_row['auc']:>8.4f} {b0_row['mcc']:>8.4f}  "
              f"{'—':>7} {'—':>8} {'—':>8} {'—':>8} {'—':>8}  "
              f"{'—':>7} {'—':>7} {'—':>7}")
        print("─" * 120)
    for _, r in df.iterrows():
        da  = r["B2 Acc"] - r["B1 Acc"]
        df1 = r["B2 F1"]  - r["B1 F1"]
        dm  = r["B2 MCC"] - r["B1 MCC"]
        print(f"{r['Coverage']:>5.2f}  "
              f"{int(r['B1 Sel.N']):>7} {r['B1 Acc']:>8.4f} {r['B1 F1']:>8.4f} "
              f"{r['B1 AUC']:>8.4f} {r['B1 MCC']:>8.4f}  "
              f"{int(r['B2 Sel.N']):>7} {r['B2 Acc']:>8.4f} {r['B2 F1']:>8.4f} "
              f"{r['B2 AUC']:>8.4f} {r['B2 MCC']:>8.4f}  "
              f"{da:>+7.4f} {df1:>+7.4f} {dm:>+7.4f}")
    print("─" * 120)


def print_confusion(y_true, pred, keep, name):
    yt, yp = y_true[keep], pred[keep]
    cm = confusion_matrix(yt, yp)
    print(f"\n[{name}] selected subset confusion matrix (n={keep.sum()})")
    print(f"  TN={cm[0,0]:4d}  FP={cm[0,1]:4d}")
    print(f"  FN={cm[1,0]:4d}  TP={cm[1,1]:4d}")
    print(f"  per-class precision/recall:")
    print(classification_report(yt, yp, digits=4, zero_division=0))


def plot_rc(b1_pack, b2_pack, target_cov, path="rc_curve_b1_vs_b2.png"):
    plt.figure(figsize=(7, 5))
    for label, (yt, prob, unc), color, ls in [
        ("B1 Selective Gate (MCP)",       b1_pack, "steelblue", "-"),
        ("B2 Joint/Improved Gate (SELE)", b2_pack, "tomato",    "--"),
    ]:
        cov, risk = rc_curve(yt, prob, unc)
        a = aurc(yt, prob, unc)
        plt.plot(cov, risk, color=color, linestyle=ls,
                 label=f"{label}  AuRC={a:.4f}")
    plt.axvline(target_cov, color="gray", linestyle=":", alpha=0.7,
                label=f"target_cov={target_cov:.0%}")
    plt.xlabel("Coverage"); plt.ylabel("Selective Risk")
    plt.title("RC Curve: B1 (MCP) vs B2 (SELE) — Test set")
    plt.legend(fontsize=8); plt.grid(True); plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"[Saved] {path}")


def plot_coverage_perf(b1_unc, b2_unc, y_true, proba,
                        path="coverage_performance_curve.png"):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric, ylabel in zip(
            axes, ["acc", "f1", "mcc"],
            ["Selective Accuracy", "Selective macro-F1", "Selective MCC"]):
        for label, unc, color, ls in [
            ("B1 MCP",  b1_unc, "steelblue", "-"),
            ("B2 SELE", b2_unc, "tomato",    "--"),
        ]:
            covs, perfs = coverage_perf_curve(y_true, proba, unc, metric=metric)
            ax.plot(covs, perfs, color=color, linestyle=ls, label=label)
        ax.set_xlabel("Coverage"); ax.set_ylabel(ylabel)
        ax.set_title(ylabel); ax.grid(True); ax.legend(fontsize=8)
    plt.suptitle("Coverage–Performance Curves (Test set)", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"[Saved] {path}")


def plot_loss_curves(lstm_train_losses, lstm_val_losses,
                     sele_train_losses_dict, sele_val_losses_dict,
                     best_C,
                     path="loss_curves.png"):
    """
    Plot the loss curves of B0 / B1 / B2 side by side in one figure for easier comparison.

    Left panel  — B0: LSTM classifier Cross-Entropy loss (Train / Val)
    Middle panel — B1: the MCP gate does not train an independent model and reuses the B0 classifier;
              therefore the same CE loss curves as B0 are shown here, with an annotation that
              "B1 shares classifier with B0".
    Right panel — B2: SELE scorer (best C) SELE proxy loss (Train / Val)
              including validation-loss reference lines for all C values in lighter colors.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ── Left panel: B0 ──────────────────────────────────────
    ax = axes[0]
    epochs_b0 = range(1, len(lstm_train_losses) + 1)
    ax.plot(epochs_b0, lstm_train_losses,
            color="steelblue", linewidth=2, label="B0 Train CE Loss")
    ax.plot(epochs_b0, lstm_val_losses,
            color="steelblue", linewidth=2, linestyle="--",
            label="B0 Val CE Loss")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax.set_title("B0 — LSTM Classifier\n(Cross-Entropy Loss)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.4)

    # ── Middle panel: B1 ────────────────────────────────────
    # B1 (MCP) does not train an independent model and directly reuses the CE loss from the B0 classifier
    ax = axes[1]
    ax.plot(epochs_b0, lstm_train_losses,
            color="darkorange", linewidth=2, label="B1 Train CE Loss\n(shared w/ B0)")
    ax.plot(epochs_b0, lstm_val_losses,
            color="darkorange", linewidth=2, linestyle="--",
            label="B1 Val CE Loss\n(shared w/ B0)")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax.set_title("B1 — MCP Heuristic Gate\n(Shares Classifier with B0)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.4)
    # Add an annotation to clarify that B1 has no separate training stage
    ax.text(0.97, 0.05,
            "No separate training.\nMCP gate applied post-hoc.",
            transform=ax.transAxes, fontsize=8, color="gray",
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.7))

    # ── Right panel: B2 ─────────────────────────────────────
    ax = axes[2]
    # Validation-loss curves for all C values as light reference lines
    ref_colors = plt.cm.Greys(np.linspace(0.3, 0.65, len(sele_val_losses_dict)))
    for (C, va_losses), rc in zip(sele_val_losses_dict.items(), ref_colors):
        if C == best_C:
            continue
        ax.plot(range(1, len(va_losses) + 1), va_losses,
                color=rc, linewidth=1, linestyle=":", alpha=0.6,
                label=f"Val (C={C})")

    # Highlight the train / validation curves for the best C
    best_tr = sele_train_losses_dict[best_C]
    best_va = sele_val_losses_dict[best_C]
    ax.plot(range(1, len(best_tr) + 1), best_tr,
            color="tomato", linewidth=2.5,
            label=f"B2 Train SELE (C={best_C}, best)")
    ax.plot(range(1, len(best_va) + 1), best_va,
            color="tomato", linewidth=2.5, linestyle="--",
            label=f"B2 Val SELE (C={best_C}, best)")

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("SELE Proxy Loss", fontsize=11)
    ax.set_title(f"B2 — SELE Learned Gate\n(Best C={best_C}, all C val refs shown)",
                 fontsize=12)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.4)

    plt.suptitle("B0 / B1 / B2 — Training Loss Curves Comparison", fontsize=14,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {path}")


def save_csvs(t1_rows, matched_df):
    pd.DataFrame(t1_rows).to_csv("results_table1.csv", index=False)
    matched_df.to_csv("results_table2_matched.csv", index=False)
    print("[Saved] results_table1.csv  results_table2_matched.csv")


# ─────────────────────────────────────────────────────────────
# 11) 单次运行（给定seed）
# ─────────────────────────────────────────────────────────────
def run_one_seed(seed: int, cfg: Config,
                 X, y, gate_y, meta, dates, raw_rets):
    """
    Run the full B0/B1/B2 pipeline for a given seed and return a metrics dictionary.
    """
    set_seed(seed)
    print(f"\n{'='*60}")
    print(f"  SEED = {seed}")
    print(f"{'='*60}")

    # ── Split & standardize ─────────────────────────────────
    (Xtr,ytr,gtr,mtr,rtr), (Xva,yva,gva,mva,rva), (Xte,yte,gte,mte,rte) = \
        time_split(X, y, gate_y, meta, dates, raw_rets, cfg)
    Xtr, Xva, Xte = standardize(Xtr, Xva, Xte)

    train_loader = DataLoader(SeqDataset(Xtr,ytr,gtr), cfg.batch_size,
                              shuffle=True,  drop_last=False)
    val_loader   = DataLoader(SeqDataset(Xva,yva,gva), cfg.batch_size,
                              shuffle=False, drop_last=False)
    test_loader  = DataLoader(SeqDataset(Xte,yte,gte), cfg.batch_size,
                              shuffle=False, drop_last=False)

    # ── B0 ───────────────────────────────────────────────────
    print(f"\n[1/4] Training LSTM classifier (B0) ...")
    model = LSTMWithAttention(Xtr.shape[-1], cfg.hidden_size,
                              cfg.num_layers, cfg.dropout)
    model, _, _ = train_lstm(model, train_loader, val_loader, cfg)
    b0_test = eval_clf(model, test_loader, cfg.device)

    # ── Temperature scaling ─────────────────────────────────
    print(f"\n[2/4] Temperature scaling ...")
    val_logits,  val_yt  = collect_logits(model, val_loader,  cfg.device)
    test_logits, test_yt = collect_logits(model, test_loader, cfg.device)
    scaler = fit_temperature(val_logits, val_yt, cfg.device)

    def calibrate(logits):
        return scaler(logits.to(cfg.device)).detach().cpu()

    val_logits_c  = calibrate(val_logits)
    test_logits_c = calibrate(test_logits)
    test_probs    = torch.softmax(test_logits_c, dim=1)[:,1].numpy()
    clf_pred      = (test_probs >= 0.5).astype(int)

    # Full-set classification metrics for B1/B2 (shared classifier)
    clf_full = {
        "acc": float(accuracy_score(yte, clf_pred)),
        "f1":  float(f1_score(yte, clf_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(yte, clf_pred)),
    }

    # ── B1: MCP gate ────────────────────────────────────────
    print(f"\n[3/4] B1: MCP heuristic gate ...")
    unc_b1_val  = mcp_uncertainty(val_logits_c)
    unc_b1_test = mcp_uncertainty(test_logits_c)
    theta_b1    = threshold_for_coverage(unc_b1_val, cfg.target_coverage)
    b1_sel      = selective_metrics_at_theta(yte, test_probs, unc_b1_test, theta_b1)

    # ── B2: SELE learned gate ───────────────────────────────
    print(f"\n[4/4] B2: SELE learned gate ...")
    phi_tr, ce_tr, _ = collect_phi_and_ce_loss(model, train_loader, cfg.device, scaler)
    phi_va, ce_va, _ = collect_phi_and_ce_loss(model, val_loader,   cfg.device, scaler)
    phi_te, ce_te, _ = collect_phi_and_ce_loss(model, test_loader,  cfg.device, scaler)
    repr_dim = phi_tr.shape[1]

    # Build reliability-based gate labels from calibrated classifier probabilities.
    train_probs_2d, train_y_true = collect_calibrated_probs(model, train_loader, cfg.device, scaler)
    val_probs_2d,   val_y_true   = collect_calibrated_probs(model, val_loader,   cfg.device, scaler)

    gate_tr_new = build_reliability_gate_labels(train_probs_2d, train_y_true, cfg.tau_margin)
    gate_va_new = build_reliability_gate_labels(val_probs_2d,   val_y_true,   cfg.tau_margin)

    print(f"[B2] reliability gate positives: train={gate_tr_new.mean():.3f}, val={gate_va_new.mean():.3f}, tau_margin={cfg.tau_margin:.3f}")

    best_C, best_v, best_scorer = cfg.sele_reg_C, float("inf"), None
    for C in [2.0, 3.0, 4.0, 5.0, 6.0]:
        cfg.sele_reg_C = C
        s_tmp = SELEScorer(repr_dim)
        s_tmp, _, _ = train_sele_scorer(
            s_tmp, phi_tr, ce_tr, gate_tr_new,
            phi_va, ce_va, gate_va_new, cfg)
        s_tmp.eval()
        with torch.no_grad():
            sv = s_tmp(torch.from_numpy(phi_va).to(cfg.device))
            lv = torch.from_numpy(ce_va).to(cfg.device)
            v  = sele_proxy_loss_cross_chunk(sv, sv, lv).item()
        if v < best_v:
            best_v, best_C, best_scorer = v, C, s_tmp
    cfg.sele_reg_C = best_C

    unc_b2_val  = get_sele_unc(best_scorer, phi_va, cfg.device)
    unc_b2_test = get_sele_unc(best_scorer, phi_te, cfg.device)
    theta_b2    = threshold_for_coverage(unc_b2_val, cfg.target_coverage)
    b2_sel      = selective_metrics_at_theta(yte, test_probs, unc_b2_test, theta_b2)

    # ── Matched coverage ────────────────────────────────────
    matched_df = matched_coverage_table(
        yte, test_probs, unc_b1_test, unc_b2_test, cfg.eval_coverages)
    matched_rows = {}
    for _, row in matched_df.iterrows():
        cov_key = f"cov{int(row['Coverage']*100):03d}"
        matched_rows[f"{cov_key}_b1_acc"] = row["B1 Acc"]
        matched_rows[f"{cov_key}_b1_mcc"] = row["B1 MCC"]
        matched_rows[f"{cov_key}_b2_acc"] = row["B2 Acc"]
        matched_rows[f"{cov_key}_b2_mcc"] = row["B2 MCC"]

    # ── Coverage sensitivity: B1/B2 performance under different coverage targets ──
    sensitivity_coverages = [0.1, 0.2, 0.3, 0.4, 0.5]
    sens_rows = {}
    for cov in sensitivity_coverages:
        cov_key = f"sens{int(cov*10):02d}"
        # B1
        theta_b1_s = threshold_for_coverage(unc_b1_val, cov)
        m_b1 = selective_metrics_at_theta(yte, test_probs, unc_b1_test, theta_b1_s)
        sens_rows[f"{cov_key}_b1_realcov"] = m_b1["coverage"]
        sens_rows[f"{cov_key}_b1_acc"]     = m_b1["sel_acc"]
        sens_rows[f"{cov_key}_b1_f1"]      = m_b1["sel_f1"]
        sens_rows[f"{cov_key}_b1_mcc"]     = m_b1["sel_mcc"]
        # B2
        theta_b2_s = threshold_for_coverage(unc_b2_val, cov)
        m_b2 = selective_metrics_at_theta(yte, test_probs, unc_b2_test, theta_b2_s)
        sens_rows[f"{cov_key}_b2_realcov"] = m_b2["coverage"]
        sens_rows[f"{cov_key}_b2_acc"]     = m_b2["sel_acc"]
        sens_rows[f"{cov_key}_b2_f1"]      = m_b2["sel_f1"]
        sens_rows[f"{cov_key}_b2_mcc"]     = m_b2["sel_mcc"]

    result = {
        # B0
        "b0_acc": b0_test["acc"], "b0_f1": b0_test["f1"], "b0_mcc": b0_test["mcc"],
        # B1 全量（共享分类器）
        "b1_acc": clf_full["acc"], "b1_f1": clf_full["f1"], "b1_mcc": clf_full["mcc"],
        # B1 selective @ target_coverage
        "b1_sel_cov": b1_sel["coverage"], "b1_sel_acc": b1_sel["sel_acc"],
        "b1_sel_f1":  b1_sel["sel_f1"],   "b1_sel_mcc": b1_sel["sel_mcc"],
        # B2 全量（共享分类器）
        "b2_acc": clf_full["acc"], "b2_f1": clf_full["f1"], "b2_mcc": clf_full["mcc"],
        # B2 selective @ target_coverage
        "b2_sel_cov": b2_sel["coverage"], "b2_sel_acc": b2_sel["sel_acc"],
        "b2_sel_f1":  b2_sel["sel_f1"],   "b2_sel_mcc": b2_sel["sel_mcc"],
        # test size
        "test_n": len(yte),
    }
    result.update(matched_rows)
    result.update(sens_rows)
    return result


# ─────────────────────────────────────────────────────────────
# 12) 汇总表打印
# ─────────────────────────────────────────────────────────────
def print_summary_table(all_results: list):
    """
    all_results: list of dicts, where each dict stores the results of one seed.
    Print mean ± std in a format similar to the PatchTST tables.
    """
    df = pd.DataFrame(all_results)
    sep = "─" * 80

    print(f"\n{'='*80}")
    print("  LSTM Multi-Seed Summary  (mean ± std)")
    print(f"{'='*80}")

    # ── Table A: Full-set classification performance ────────
    print(f"\nTable A. Overall classification performance on the full test set.")
    print(f"  (Test N = {int(df['test_n'].mean())})")
    print(sep)
    print(f"{'Model':<28} {'Acc.':>18} {'F1':>18} {'MCC':>18}")
    print(sep)

    for model_key, label in [
        ("b0", "LSTM-B0"),
        ("b1", "LSTM-B1 (shared clf)"),
        ("b2", "LSTM-B2 (shared clf)"),
    ]:
        acc_m = df[f"{model_key}_acc"].mean()
        acc_s = df[f"{model_key}_acc"].std()
        f1_m  = df[f"{model_key}_f1"].mean()
        f1_s  = df[f"{model_key}_f1"].std()
        mcc_m = df[f"{model_key}_mcc"].mean()
        mcc_s = df[f"{model_key}_mcc"].std()
        print(f"{label:<28} "
              f"{acc_m:.3f} ± {acc_s:.3f}   "
              f"{f1_m:.3f} ± {f1_s:.3f}   "
              f"{mcc_m:.3f} ± {mcc_s:.3f}")
    print(sep)

    # ── Table B: Selective prediction performance ───────────
    print(f"\nTable B. Selective prediction performance (selected subset only).")
    print(f"  Target coverage = {0.30:.2f}")
    print(sep)
    print(f"{'Model':<20} {'Coverage':>16} {'Sel. Acc.':>18} {'Sel. F1':>18} {'Sel. MCC':>18}")
    print(sep)

    for model_key, label in [
        ("b1", "LSTM-B1"),
        ("b2", "LSTM-B2"),
    ]:
        cov_m = df[f"{model_key}_sel_cov"].mean()
        cov_s = df[f"{model_key}_sel_cov"].std()
        acc_m = df[f"{model_key}_sel_acc"].mean()
        acc_s = df[f"{model_key}_sel_acc"].std()
        f1_m  = df[f"{model_key}_sel_f1"].mean()
        f1_s  = df[f"{model_key}_sel_f1"].std()
        mcc_m = df[f"{model_key}_sel_mcc"].mean()
        mcc_s = df[f"{model_key}_sel_mcc"].std()
        print(f"{label:<20} "
              f"{cov_m:.3f} ± {cov_s:.3f}   "
              f"{acc_m:.3f} ± {acc_s:.3f}   "
              f"{f1_m:.3f} ± {f1_s:.3f}   "
              f"{mcc_m:.3f} ± {mcc_s:.3f}")
    print(sep)

    # ── Table C: Matched coverage ───────────────────────────
    eval_covs = [0.20, 0.25, 0.30, 0.35, 0.40]
    print(f"\nTable C. Selective prediction under matched coverage (LSTM backbone).")
    print(f"  (mean ± std over {len(df)} seeds)")
    print(sep)
    print(f"{'Cov':>5}  {'B1 Acc':>14} {'B1 MCC':>14} {'B2 Acc':>14} {'B2 MCC':>14} {'ΔAcc':>8} {'ΔMCC':>8}")
    print(sep)
    b0_acc_m = df["b0_acc"].mean(); b0_mcc_m = df["b0_mcc"].mean()
    print(f"{'B0':>5}  {b0_acc_m:.4f}{'':>9} {b0_mcc_m:+.4f}{'':>9} {'--':>14} {'--':>14} {'--':>8} {'--':>8}")
    print(sep)
    matched_summary_rows = []
    for cov in eval_covs:
        cov_key = f"cov{int(cov*100):03d}"
        b1a = f"{cov_key}_b1_acc"; b1m = f"{cov_key}_b1_mcc"
        b2a = f"{cov_key}_b2_acc"; b2m = f"{cov_key}_b2_mcc"
        if b1a not in df.columns: continue
        b1a_m,b1a_s = df[b1a].mean(),df[b1a].std()
        b1m_m,b1m_s = df[b1m].mean(),df[b1m].std()
        b2a_m,b2a_s = df[b2a].mean(),df[b2a].std()
        b2m_m,b2m_s = df[b2m].mean(),df[b2m].std()
        da_m = (df[b2a]-df[b1a]).mean(); da_s = (df[b2a]-df[b1a]).std()
        dm_m = (df[b2m]-df[b1m]).mean(); dm_s = (df[b2m]-df[b1m]).std()
        print(f"{cov:>5.2f}  {b1a_m:.4f}±{b1a_s:.4f}  {b1m_m:+.4f}±{b1m_s:.4f}  "
              f"{b2a_m:.4f}±{b2a_s:.4f}  {b2m_m:+.4f}±{b2m_s:.4f}  "
              f"{da_m:+.4f}  {dm_m:+.4f}")
        matched_summary_rows.append({
            "Coverage": cov,
            "B1 Acc": f"{b1a_m:.4f} ± {b1a_s:.4f}",
            "B1 MCC": f"{b1m_m:+.4f} ± {b1m_s:.4f}",
            "B2 Acc": f"{b2a_m:.4f} ± {b2a_s:.4f}",
            "B2 MCC": f"{b2m_m:+.4f} ± {b2m_s:.4f}",
            "Delta Acc": f"{da_m:+.4f} ± {da_s:.4f}",
            "Delta MCC": f"{dm_m:+.4f} ± {dm_s:.4f}",
        })
    print(sep)

    # ── Table D: Coverage sensitivity for B1 & B2 ───────────
    sens_covs = [0.1, 0.2, 0.3, 0.4, 0.5]
    for model_key, model_label in [("b1", "B1 (MCP)"), ("b2", "B2 (SELE)")]:
        print(f"\nTable D-{model_key.upper()}. LSTM {model_label} coverage sensitivity.")
        print(f"  (mean ± std over {len(df)} seeds)")
        print(sep)
        print(f"{'Target Cov':>10} {'Realised Cov':>16} {'Sel. Acc.':>16} {'Sel. F1':>14} {'Sel. MCC':>14}")
        print(sep)
        sens_rows_out = []
        for cov in sens_covs:
            cov_key = f"sens{int(cov*10):02d}"
            rc  = f"{cov_key}_{model_key}_realcov"
            acc = f"{cov_key}_{model_key}_acc"
            f1  = f"{cov_key}_{model_key}_f1"
            mcc = f"{cov_key}_{model_key}_mcc"
            if rc not in df.columns: continue
            rc_m,rc_s   = df[rc].mean(),df[rc].std()
            acc_m,acc_s = df[acc].mean(),df[acc].std()
            f1_m,f1_s   = df[f1].mean(),df[f1].std()
            mcc_m,mcc_s = df[mcc].mean(),df[mcc].std()
            print(f"{cov:>10.1f}  {rc_m:.3f}±{rc_s:.3f}   "
                  f"{acc_m:.3f}±{acc_s:.3f}   "
                  f"{f1_m:.3f}±{f1_s:.3f}   "
                  f"{mcc_m:+.3f}±{mcc_s:.3f}")
            sens_rows_out.append({
                "Target Cov":   cov,
                "Realised Cov": f"{rc_m:.3f} ± {rc_s:.3f}",
                "Sel. Acc.":    f"{acc_m:.3f} ± {acc_s:.3f}",
                "Sel. F1":      f"{f1_m:.3f} ± {f1_s:.3f}",
                "Sel. MCC":     f"{mcc_m:+.3f} ± {mcc_s:.3f}",
            })
        print(sep)
        fname = f"results_sensitivity_lstm_{model_key}.csv"
        pd.DataFrame(sens_rows_out).to_csv(fname, index=False)
        print(f"[Saved] {fname}")

    # ── Save CSV files ───────────────────────────────────────
    df.to_csv("results_all_seeds.csv", index=False)
    print("\n[Saved] results_all_seeds.csv")

    if matched_summary_rows:
        pd.DataFrame(matched_summary_rows).to_csv(
            "results_matched_coverage.csv", index=False)
        print("[Saved] results_matched_coverage.csv")

    summary = {}
    for col in df.columns:
        if col in ("test_n", "seed"): continue
        try:
            summary[col + "_mean"] = df[col].mean()
            summary[col + "_std"]  = df[col].std()
        except Exception:
            pass
    pd.DataFrame([summary]).to_csv("results_summary.csv", index=False)
    print("[Saved] results_summary.csv")


# ─────────────────────────────────────────────────────────────
# 13) Main
# ─────────────────────────────────────────────────────────────
SEEDS = [7, 21, 42, 66, 123]


def main():
    cfg = Config()
    print(f"Device    : {cfg.device}")
    print(f"PKL       : {cfg.pkl_path}")
    print(f"delta_tc  : {cfg.delta_tc}  (gate label threshold)")
    print(f"Seeds     : {SEEDS}")

    # ── Load and build the dataset (only once) ──────────────
    print("\n[Loading pkl] ...")
    samples = load_pkl(cfg.pkl_path)
    print(f"  total: {len(samples)}")

    print("\n[Building dataset] ...")
    X, y, gate_y, meta, dates, raw_rets = build_dataset(samples, cfg)
    print(f"  X={X.shape}  label pos={y.mean():.3f}")

    # ── Multi-seed loop ─────────────────────────────────────
    all_results = []
    for seed in SEEDS:
        result = run_one_seed(seed, cfg, X, y, gate_y, meta, dates, raw_rets)
        result["seed"] = seed
        all_results.append(result)
        print(f"\n  [Seed {seed} done] "
              f"B0 acc={result['b0_acc']:.4f} | "
              f"B1 sel_acc={result['b1_sel_acc']:.4f} | "
              f"B2 sel_acc={result['b2_sel_acc']:.4f}")

    # ── Summary output ───────────────────────────────────────
    print_summary_table(all_results)


if __name__ == "__main__":
    main()
