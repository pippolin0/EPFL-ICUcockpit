"""Simple baseline survival models for predicting time to Return of Consciousness (RoC)."""

from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sksurv.functions import StepFunction
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
from sksurv.metrics import (
    brier_score,
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.util import Surv

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from data_preparation.data_preparation import impute_fold


def load_data(processed_dir=None, resolution="10s"):
    """Load processed X_<resolution>.parquet and y_<resolution>.parquet files."""
    if processed_dir is None:
        processed_dir = REPO_ROOT / "data" / "processed"
    processed_dir = Path(processed_dir)

    X = pd.read_parquet(processed_dir / f"X_{resolution}.parquet")
    y = pd.read_parquet(processed_dir / f"y_{resolution}.parquet")
    return X, y


def select_landmarks(X, y, spacing_seconds=10):
    """Keep one prediction timestamp every `spacing_seconds` within each episode."""
    if spacing_seconds <= 1:
        return X, y

    times = pd.Series(X.index.get_level_values("Time"), index=X.index)
    episode_start = times.groupby(level=["ID", "episode_id"]).transform("min")
    keep = ((times - episode_start) % pd.Timedelta(seconds=spacing_seconds)) == pd.Timedelta(0)
    return X.loc[keep], y.loc[keep]


def prepare_fold(X, y, fold):
    """Hold out `test_fold == fold` (20%) for testing and use all remaining folds (80%) for training."""
    is_test = X.index.get_level_values("test_fold") == fold
    X_train, X_test = impute_fold(X.loc[~is_test], X.loc[is_test])

    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), index=X_train.index, columns=X_train.columns)
    X_test = pd.DataFrame(scaler.transform(X_test), index=X_test.index, columns=X_test.columns)

    y_train = Surv.from_dataframe("event_observed", "time_to_roc", y.loc[~is_test])
    y_test = Surv.from_dataframe("event_observed", "time_to_roc", y.loc[is_test])
    return X_train, X_test, y_train, y_test


# --- Baseline model training functions ---


def train_kaplan_meier(y_train):
    """Baseline 1: Kaplan-Meier survival curve (uses no features)."""
    times, surv_prob = kaplan_meier_estimator(y_train["event_observed"], y_train["time_to_roc"])
    if times[0] > 0:
        times = np.insert(times, 0, 0.0)
        surv_prob = np.insert(surv_prob, 0, 1.0)
    return StepFunction(times, surv_prob)


def train_coxph_loc(X_train, y_train):
    """Baseline 2: Cox Proportional Hazards using only `time_since_last_loc`."""
    model = CoxPHSurvivalAnalysis()
    model.fit(X_train[["time_since_last_loc"]], y_train)
    return model


def train_coxnet(X_train, y_train, l1_ratio=0.5, alpha=0.01):
    """Baseline 3: Elastic-Net Cox model (Coxnet) using all 48 features."""
    model = CoxnetSurvivalAnalysis(
        l1_ratio=l1_ratio,
        alphas=[alpha],
        fit_baseline_model=True,
    )
    model.fit(X_train, y_train)
    return model


def tune_coxnet(
    X,
    y,
    train_folds=(1, 2, 3, 4),
    l1_ratios=(0.1, 0.5, 1.0),
    alphas=(0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.3),
):
    """Run CV strictly on `train_folds` (leaving the outer test fold untouched) to pick (l1_ratio, alpha)."""
    in_train = X.index.get_level_values("test_fold").isin(train_folds)
    X_dev, y_dev = X.loc[in_train], y.loc[in_train]
    inner_splits = [prepare_fold(X_dev, y_dev, val_fold) for val_fold in train_folds]

    records = []
    for l1_ratio in l1_ratios:
        for alpha in alphas:
            c_scores = []
            for X_tr, X_val, y_tr, y_val in inner_splits:
                model = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, alphas=[alpha], fit_baseline_model=False)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="all coefficients are zero")
                    model.fit(X_tr, y_tr)
                risk = model.predict(X_val)
                if np.all(risk == risk[0]):
                    c_scores.append(0.5)
                else:
                    c_idx = concordance_index_censored(y_val["event_observed"], y_val["time_to_roc"], risk)[0]
                    c_scores.append(c_idx)
            records.append(
                {
                    "l1_ratio": l1_ratio,
                    "alpha": alpha,
                    "mean_val_c_index": float(np.mean(c_scores)),
                    "std_val_c_index": float(np.std(c_scores, ddof=1)),
                }
            )

    cv_df = pd.DataFrame(records).sort_values("mean_val_c_index", ascending=False).reset_index(drop=True)
    best = cv_df.iloc[0]
    return float(best["l1_ratio"]), float(best["alpha"]), cv_df


# --- Evaluation & CV loop ---


def limit_follow_up(y, cutoff):
    """Cap follow-up times at `cutoff` seconds for bounded evaluation."""
    bounded = y.copy()
    beyond = bounded["time_to_roc"] >= cutoff
    bounded["event_observed"][beyond] = False
    bounded["time_to_roc"][beyond] = cutoff
    return bounded


def evaluate_predictions(risk_scores, surv_probs, y_train, y_test, horizons=(30, 60, 120, 300)):
    """Compute C-index, dynamic AUROC, and Brier scores on held-out fold predictions."""
    horizons = np.asarray(horizons, dtype=int)
    eval_times = np.arange(horizons[0], horizons[-1] + 1)
    cutoff = np.nextafter(float(horizons[-1]), np.inf)

    train_eval = limit_follow_up(y_train, cutoff)
    test_eval = limit_follow_up(y_test, cutoff)

    if np.all(risk_scores == risk_scores[0]):
        harrell = 0.5
        uno = 0.5
        auc = np.full(len(horizons), 0.5)
    else:
        harrell = concordance_index_censored(test_eval["event_observed"], test_eval["time_to_roc"], risk_scores)[0]
        uno = concordance_index_ipcw(train_eval, test_eval, risk_scores, tau=cutoff)[0]
        auc, _ = cumulative_dynamic_auc(train_eval, test_eval, risk_scores, horizons)

    _, brier = brier_score(train_eval, test_eval, surv_probs[:, horizons - eval_times[0]], horizons)
    ibs = integrated_brier_score(train_eval, test_eval, surv_probs, eval_times)

    return {
        "Harrell C-index": harrell,
        "Uno C-index": uno,
        **{f"AUROC {t} s": val for t, val in zip(horizons, auc)},
        **{f"Brier {t} s": val for t, val in zip(horizons, brier)},
        "Integrated Brier score": ibs,
    }


def run_all_baselines(
    X,
    y,
    folds=(1, 2, 3, 4, 5),
    horizons=(30, 60, 120, 300),
    l1_ratio=None,
    alpha=None,
):
    """Train on all non-held-out folds (80%) and evaluate on each held-out fold (20%) with nested CV tuning."""
    horizons = np.asarray(horizons, dtype=int)
    eval_times = np.arange(horizons[0], horizons[-1] + 1)
    all_folds = sorted(X.index.get_level_values("test_fold").unique())
    rows = []

    for fold in folds:
        X_train, X_test, y_train, y_test = prepare_fold(X, y, fold)

        if l1_ratio is None or alpha is None:
            inner_folds = [f for f in all_folds if f != fold]
            fold_l1, fold_alpha, _ = tune_coxnet(X, y, train_folds=inner_folds)
        else:
            fold_l1, fold_alpha = l1_ratio, alpha

        # 1. Kaplan-Meier (no features)
        km_curve = train_kaplan_meier(y_train)
        km_risk = np.zeros(len(X_test))
        km_surv = np.tile(km_curve(eval_times), (len(X_test), 1))
        km_metrics = evaluate_predictions(km_risk, km_surv, y_train, y_test, horizons)
        rows.append({"model": "Kaplan-Meier", "fold": fold, **km_metrics})

        # 2. CoxPH (time_since_last_loc only)
        X_test_loc = X_test[["time_since_last_loc"]]
        coxph_model = train_coxph_loc(X_train, y_train)
        coxph_risk = coxph_model.predict(X_test_loc)
        coxph_surv = np.asarray([fn(eval_times) for fn in coxph_model.predict_survival_function(X_test_loc)])
        coxph_metrics = evaluate_predictions(coxph_risk, coxph_surv, y_train, y_test, horizons)
        rows.append({"model": "CoxPH (LOC only)", "fold": fold, **coxph_metrics})

        # 3. Coxnet (all 48 features)
        coxnet_model = train_coxnet(X_train, y_train, l1_ratio=fold_l1, alpha=fold_alpha)
        coxnet_risk = coxnet_model.predict(X_test)
        coxnet_surv = np.asarray([fn(eval_times) for fn in coxnet_model.predict_survival_function(X_test)])
        coxnet_metrics = evaluate_predictions(coxnet_risk, coxnet_surv, y_train, y_test, horizons)
        rows.append({"model": "Coxnet (all features)", "fold": fold, **coxnet_metrics})

        nonzero = int(np.sum(coxnet_model.coef_ != 0))
        print(
            f"Fold {fold} (train={len(X_train)}, test={len(X_test)}) | "
            f"Coxnet l1_ratio={fold_l1}, alpha={fold_alpha} ({nonzero}/48 active features)"
        )

    results_df = pd.DataFrame(rows)
    summary_df = (
        results_df.drop(columns=["fold"])
        .groupby("model", sort=False)
        .agg(["mean", "std"])
    )
    return results_df, summary_df


# --- Simple plotting functions ---


def plot_global_metrics(results_df):
    """Grouped bar chart (mean ± std across folds) for Harrell C-index, Uno C-index, and IBS."""
    metrics = ["Harrell C-index", "Uno C-index", "Integrated Brier score"]
    models = list(dict.fromkeys(results_df["model"]))
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, model_name in enumerate(models):
        sub = results_df[results_df["model"] == model_name][metrics]
        means = sub.mean()
        stds = sub.std().fillna(0.0)
        offset = (i - (len(models) - 1) / 2) * width
        ax.bar(x + offset, means, width=width, yerr=stds, capsize=4, label=model_name)

    ax.set_xticks(x)
    ax.set_xticklabels(["Harrell C-index (↑)", "Uno C-index (↑)", "Integrated Brier (↓)"])
    ax.set_title("Global Baseline Metrics")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_horizon_metrics(results_df, horizons=(30, 60, 120, 300)):
    """Line plots (mean ± std across folds) of time-dependent AUROC(t) and Brier Score(t)."""
    horizons = np.asarray(horizons, dtype=int)
    models = list(dict.fromkeys(results_df["model"]))
    auroc_cols = [f"AUROC {t} s" for t in horizons]
    brier_cols = [f"Brier {t} s" for t in horizons]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for model_name in models:
        sub = results_df[results_df["model"] == model_name]
        axes[0].errorbar(
            horizons, sub[auroc_cols].mean(), yerr=sub[auroc_cols].std().fillna(0.0),
            marker="o", capsize=3, label=model_name,
        )
        axes[1].errorbar(
            horizons, sub[brier_cols].mean(), yerr=sub[brier_cols].std().fillna(0.0),
            marker="s", capsize=3, label=model_name,
        )

    axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axes[0].set_title("Time-Dependent AUROC (↑ better)")
    axes[0].set_xlabel("Horizon (s)")
    axes[0].set_ylabel("AUROC")
    axes[0].set_xticks(horizons)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].set_title("Time-Dependent Brier Score (↓ better)")
    axes[1].set_xlabel("Horizon (s)")
    axes[1].set_ylabel("Brier Score")
    axes[1].set_xticks(horizons)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.tight_layout()
    return fig


def plot_survival_curves(X, y, fold=1, max_time=300, l1_ratio=None, alpha=None):
    """Plot group-averaged predicted survival curves S(t) for far (>= 240 s) vs. close (<= 30 s) test snapshots."""
    X_train, X_test, y_train, y_test = prepare_fold(X, y, fold)
    if l1_ratio is None or alpha is None:
        all_folds = sorted(X.index.get_level_values("test_fold").unique())
        l1_ratio, alpha, _ = tune_coxnet(X, y, train_folds=[f for f in all_folds if f != fold])

    km_curve = train_kaplan_meier(y_train)
    coxph_model = train_coxph_loc(X_train, y_train)
    coxnet_model = train_coxnet(X_train, y_train, l1_ratio=l1_ratio, alpha=alpha)

    rem_times = y_test["time_to_roc"]
    groups = [
        (rem_times >= 240.0, "Far from Awakening (actual ≥ 240 s)"),
        (rem_times <= 30.0, "Close to Awakening (actual ≤ 30 s)"),
    ]
    times = np.arange(1, max_time + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (mask, title) in zip(axes, groups):
        X_sub = X_test.loc[mask]
        coxph_mean = np.mean([fn(times) for fn in coxph_model.predict_survival_function(X_sub[["time_since_last_loc"]])], axis=0)
        coxnet_mean = np.mean([fn(times) for fn in coxnet_model.predict_survival_function(X_sub)], axis=0)

        ax.plot(times, km_curve(times), label="Kaplan-Meier")
        ax.plot(times, coxph_mean, label="CoxPH (LOC only)")
        ax.plot(times, coxnet_mean, label="Coxnet (all features)")

        ax.set_title(f"{title} (n = {len(X_sub)})")
        ax.set_xlabel("Time horizon t (s)")
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)

    axes[0].set_ylabel("Mean S(t) = P(still unconscious after t s)")
    fig.tight_layout()
    return fig
