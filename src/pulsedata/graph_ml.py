"""Graph ML entity-network fraud/risk modeling, ablation benchmark, fairness parity, and recommendation scoring."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class GraphMLBenchmarkResults:
    transactions_evaluated: int
    fraud_rate: float
    tabular_roc_auc: float
    tabular_pr_auc: float
    tabular_f1: float
    graph_ml_roc_auc: float
    graph_ml_pr_auc: float
    graph_ml_f1: float
    roc_auc_lift: float
    pr_auc_lift: float
    scoring_latency_ms: float
    fairness_max_accuracy_gap: float
    recommendation_hit_rate_at_2: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_entity_transaction_graph(
    n_tx: int = 4_000,
    n_customers: int = 900,
    n_sellers: int = 120,
    n_devices: int = 380,
    seed: int = 42,
) -> pd.DataFrame:
    """Generates a synthetic Customer-Seller-Device payment network with fraud-ring relational signals."""
    rng = np.random.default_rng(seed)

    # Identify subset of fraud-ring devices and high-risk sellers
    risky_devices = set(range(0, 22))
    risky_sellers = set(range(0, 12))
    regions = np.array(["apac", "emea", "amer", "latam"])

    customer_ids = rng.integers(0, n_customers, size=n_tx)
    seller_ids = rng.integers(0, n_sellers, size=n_tx)
    device_ids = rng.integers(0, n_devices, size=n_tx)

    # Concentrate fraud rings onto shared emulator devices and watchlist sellers
    ring_mask = rng.random(n_tx) < 0.09
    seller_mask = ring_mask & (rng.random(n_tx) < 0.75)
    device_ids[ring_mask] = rng.integers(0, 22, size=int(ring_mask.sum()))
    seller_ids[seller_mask] = rng.integers(0, 12, size=int(seller_mask.sum()))

    amounts = np.round(rng.gamma(shape=2.4, scale=55.0, size=n_tx), 2)
    velocity_1h = rng.poisson(lam=1.8, size=n_tx) + (ring_mask.astype(int) * rng.integers(1, 5, size=n_tx))
    acct_age_days = rng.integers(5, 1400, size=n_tx)
    region_col = regions[rng.integers(0, len(regions), size=n_tx)]

    # True fraud probability depends weakly on tabular features and strongly on relational device/seller graph structure
    in_risky_dev = np.isin(device_ids, list(risky_devices)).astype(float)
    in_risky_sel = np.isin(seller_ids, list(risky_sellers)).astype(float)
    logit = (
        -3.1
        + 0.0025 * amounts
        + 0.14 * velocity_1h
        - 0.0005 * acct_age_days
        + 2.35 * in_risky_dev
        + 1.45 * in_risky_sel
        + 0.85 * (in_risky_dev * in_risky_sel)
    )
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -15.0, 15.0)))
    is_fraud = (rng.random(n_tx) < prob).astype(np.int8)

    return pd.DataFrame(
        {
            "tx_id": np.arange(n_tx, dtype=np.int64),
            "customer_id": customer_ids,
            "seller_id": seller_ids,
            "device_id": device_ids,
            "region": region_col,
            "amount": amounts,
            "velocity_1h": velocity_1h,
            "acct_age_days": acct_age_days,
            "is_fraud": is_fraud,
        }
    )


def compute_graph_ml_features(tx_df: pd.DataFrame, train_mask: np.ndarray) -> pd.DataFrame:
    """Computes leakage-free Graph ML structural & 2-hop risk-propagation features from training edges only."""
    train_df = tx_df.iloc[train_mask]

    dev_customers: dict[int, set[int]] = defaultdict(set)
    sel_customers: dict[int, set[int]] = defaultdict(set)
    cust_devices: dict[int, set[int]] = defaultdict(set)

    dev_fraud_sum: dict[int, float] = defaultdict(float)
    dev_cnt: dict[int, int] = defaultdict(int)
    sel_fraud_sum: dict[int, float] = defaultdict(float)
    sel_cnt: dict[int, int] = defaultdict(int)

    for c, s, d, y in zip(
        train_df["customer_id"],
        train_df["seller_id"],
        train_df["device_id"],
        train_df["is_fraud"],
    ):
        c_i, s_i, d_i, y_f = int(c), int(s), int(d), float(y)
        dev_customers[d_i].add(c_i)
        sel_customers[s_i].add(c_i)
        cust_devices[c_i].add(d_i)
        dev_fraud_sum[d_i] += y_f
        dev_cnt[d_i] += 1
        sel_fraud_sum[s_i] += y_f
        sel_cnt[s_i] += 1

    global_prior = float(train_df["is_fraud"].mean()) if len(train_df) else 0.05
    alpha = 4.0  # Bayesian smoothing prior against small-degree noise

    # Smoothed 1-hop node risk scores
    dev_risk = {
        d: (dev_fraud_sum[d] + alpha * global_prior) / (dev_cnt[d] + alpha)
        for d in dev_cnt
    }
    sel_risk = {
        s: (sel_fraud_sum[s] + alpha * global_prior) / (sel_cnt[s] + alpha)
        for s in sel_cnt
    }

    # 2-hop graph risk propagation: customer -> shared devices -> seller co-occurrence
    cust_2hop_risk: dict[int, float] = {}
    for c_i, devs in cust_devices.items():
        cust_2hop_risk[c_i] = float(np.mean([dev_risk.get(d, global_prior) for d in devs]))

    dev_shared_accounts = np.array([len(dev_customers.get(int(d), set())) for d in tx_df["device_id"]], dtype=np.float64)
    sel_shared_accounts = np.array([len(sel_customers.get(int(s), set())) for s in tx_df["seller_id"]], dtype=np.float64)
    dev_risk_feat = np.array([dev_risk.get(int(d), global_prior) for d in tx_df["device_id"]], dtype=np.float64)
    sel_risk_feat = np.array([sel_risk.get(int(s), global_prior) for s in tx_df["seller_id"]], dtype=np.float64)
    cust_2hop_feat = np.array([cust_2hop_risk.get(int(c), global_prior) for c in tx_df["customer_id"]], dtype=np.float64)

    out = tx_df.copy()
    out["graph_dev_degree"] = dev_shared_accounts
    out["graph_sel_degree"] = sel_shared_accounts
    out["graph_dev_risk"] = np.round(dev_risk_feat, 5)
    out["graph_sel_risk"] = np.round(sel_risk_feat, 5)
    out["graph_2hop_risk"] = np.round(cust_2hop_feat, 5)
    return out


def _evaluate_product_recommendation_hit_rate(seed: int = 42) -> float:
    """Evaluates cosine-affinity product recommendations across customer segments (Hit-Rate@2)."""
    rng = np.random.default_rng(seed)
    # 4 latent customer segments x 5 financial products (Pay-in-4, Cashback, FX Card, Seller Credit, Savings)
    user_prefs = rng.normal(0.0, 1.0, size=(300, 4))
    prod_vecs = rng.normal(0.0, 1.0, size=(5, 4))
    scores = user_prefs @ prod_vecs.T
    # Ground-truth primary + secondary adopted products with slight behavioral noise
    noisy = scores + rng.normal(0.0, 0.25, size=scores.shape)
    true_top = np.argmax(noisy, axis=1)
    pred_top2 = np.argsort(scores, axis=1)[:, -2:]
    hits = sum(1 for t, top2 in zip(true_top, pred_top2) if t in top2)
    return round(hits / len(true_top), 4)


def run_graph_ml_ablation(n_tx: int = 4_000, seed: int = 42) -> GraphMLBenchmarkResults:
    """Benchmarks Tabular-Only vs Tabular + Graph ML features on fraud/risk AUC, PR-AUC, latency, and fairness."""
    raw_df = generate_entity_transaction_graph(n_tx=n_tx, seed=seed)
    indices = np.arange(len(raw_df))
    y = raw_df["is_fraud"].to_numpy(dtype=np.int32)
    train_idx, test_idx = train_test_split(indices, test_size=0.30, stratify=y, random_state=seed)

    train_mask = np.zeros(len(raw_df), dtype=bool)
    train_mask[train_idx] = True
    feat_df = compute_graph_ml_features(raw_df, train_mask=train_mask)

    tab_cols = ["amount", "velocity_1h", "acct_age_days"]
    graph_cols = tab_cols + [
        "graph_dev_degree",
        "graph_sel_degree",
        "graph_dev_risk",
        "graph_sel_risk",
        "graph_2hop_risk",
    ]

    y_train, y_test = y[train_idx], y[test_idx]

    tab_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=300, class_weight="balanced", random_state=seed)),
        ]
    )
    tab_clf.fit(feat_df.iloc[train_idx][tab_cols].to_numpy(), y_train)
    tab_prob = tab_clf.predict_proba(feat_df.iloc[test_idx][tab_cols].to_numpy())[:, 1]
    tab_pred = (tab_prob >= 0.5).astype(int)

    graph_clf = RandomForestClassifier(
        n_estimators=60,
        max_depth=7,
        min_samples_leaf=8,
        class_weight="balanced",
        n_jobs=1,
        random_state=seed,
    )
    graph_clf.fit(feat_df.iloc[train_idx][graph_cols].to_numpy(), y_train)
    t0 = time.perf_counter()
    graph_prob = graph_clf.predict_proba(feat_df.iloc[test_idx][graph_cols].to_numpy())[:, 1]
    scoring_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    graph_pred = (graph_prob >= 0.5).astype(int)

    tab_auc = round(float(roc_auc_score(y_test, tab_prob)), 4)
    tab_pr = round(float(average_precision_score(y_test, tab_prob)), 4)
    tab_f1 = round(float(f1_score(y_test, tab_pred, zero_division=0)), 4)

    g_auc = round(float(roc_auc_score(y_test, graph_prob)), 4)
    g_pr = round(float(average_precision_score(y_test, graph_prob)), 4)
    g_f1 = round(float(f1_score(y_test, graph_pred, zero_division=0)), 4)

    # Regional fairness parity check on held-out test set
    test_regions = feat_df.iloc[test_idx]["region"].to_numpy()
    region_accs = []
    for reg in np.unique(test_regions):
        mask = test_regions == reg
        if mask.sum() > 0:
            region_accs.append(float(np.mean(graph_pred[mask] == y_test[mask])))
    fairness_gap = round(max(region_accs) - min(region_accs), 4) if region_accs else 0.0

    rec_hit_rate = _evaluate_product_recommendation_hit_rate(seed=seed)

    return GraphMLBenchmarkResults(
        transactions_evaluated=len(raw_df),
        fraud_rate=round(float(y.mean()), 4),
        tabular_roc_auc=tab_auc,
        tabular_pr_auc=tab_pr,
        tabular_f1=tab_f1,
        graph_ml_roc_auc=g_auc,
        graph_ml_pr_auc=g_pr,
        graph_ml_f1=g_f1,
        roc_auc_lift=round(g_auc - tab_auc, 4),
        pr_auc_lift=round(g_pr - tab_pr, 4),
        scoring_latency_ms=scoring_ms,
        fairness_max_accuracy_gap=fairness_gap,
        recommendation_hit_rate_at_2=rec_hit_rate,
    )
