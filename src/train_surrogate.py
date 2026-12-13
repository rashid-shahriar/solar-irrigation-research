"""Train, benchmark, and explain (SHAP) ML surrogates on the Barind LHS dataset."""

from pathlib import Path
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent

FEATURES = [
    "ppeak_w",
    "pump_rated_w",
    "tank_volume_m3",
    "area_ha",
    "boro_mean_dtw_m",
    "dtw_apr_m",
    "abstraction_cap_mm",
    "boro_mean_gpv_w_m2",
    "boro_solar_kwh_m2",
    "boro_mean_temp_c",
    "boro_rain_mm",
    "boro_et0_mm",
    "demand_mm",
]

TARGETS = ["pumped_m3", "unmet_m3", "reliability", "max_drawdown_m"]

# Physical monotonicity signs per target across FEATURES: +1 non-decreasing, -1 non-increasing, 0 free
MONOTONE_SIGNS = {
    "pumped_m3":      (+1, +1, +1, +1, -1, -1, +1, 0, 0, 0, 0, 0, +1),
    "unmet_m3":       (-1, -1, -1, +1, +1, +1, -1, 0, 0, 0, 0, 0, +1),
    "reliability":    (+1, +1, +1, -1, -1, -1, +1, 0, 0, 0, 0, 0, -1),
    "max_drawdown_m": (+1, +1,  0,  0,  0,  0,  0, 0, 0, 0, 0, 0,  0),
}


def build_models(target: str) -> dict:
    mono = MONOTONE_SIGNS[target]
    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=18, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=800, early_stopping=True, random_state=42),
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=4,
        ),
        "PhysicsXGB": XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85,
            monotone_constraints=mono, random_state=42, n_jobs=4,
        ),
    }


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    span = float(np.max(y_true) - np.min(y_true))
    nrmse_pct = 100.0 * rmse / span if span > 0 else 0.0
    return {
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
        "r2": round(float(r2), 4),
        "nrmse_pct": round(float(nrmse_pct), 2),
    }


def save_shap_plot(model, x_test: pd.DataFrame, target: str, out_dir: Path) -> pd.DataFrame:
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(x_test)
    mean_abs = np.abs(sv).mean(axis=0)
    imp = pd.DataFrame({
        "target": target,
        "feature": x_test.columns,
        "mean_abs_shap": mean_abs,
        "share_pct": 100.0 * mean_abs / mean_abs.sum(),
    }).sort_values("mean_abs_shap", ascending=False)

    plt.figure(figsize=(8, 5))
    shap.summary_plot(sv, x_test, show=False, max_display=13)
    plt.title(f"SHAP Feature Impact on {target} (Held-out 2022–2024)")
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_{target}.png", dpi=200, bbox_inches="tight")
    plt.close()
    return imp


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "barind_lhs_dataset.csv")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    x_train, x_test = train_df[FEATURES], test_df[FEATURES]

    models_dir = ROOT / "models"
    figs_dir = ROOT / "figures"
    models_dir.mkdir(exist_ok=True)
    figs_dir.mkdir(exist_ok=True)

    metric_rows = []
    shap_tables = []
    best_preds = {}
    mean_physics_ms = float(df["sim_runtime_ms"].mean())

    for target in TARGETS:
        y_train = train_df[target].to_numpy()
        y_test = test_df[target].to_numpy()
        models = build_models(target)

        best_model_name = None
        best_r2 = -np.inf
        best_model_obj = None

        for mname, model in models.items():
            t0 = time.perf_counter()
            model.fit(x_train, y_train)
            fit_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            preds = model.predict(x_test)
            if target == "reliability":
                preds = np.clip(preds, 0.0, 1.0)
            elif target in ("pumped_m3", "unmet_m3", "max_drawdown_m"):
                preds = np.clip(preds, 0.0, None)
            pred_ms_per_sample = (time.perf_counter() - t1) * 1000.0 / len(x_test)

            stats = evaluate_predictions(y_test, preds)
            speedup = mean_physics_ms / max(pred_ms_per_sample, 1e-6)
            metric_rows.append({
                "target": target,
                "model": mname,
                **stats,
                "fit_s": round(fit_s, 2),
                "pred_ms_per_run": round(pred_ms_per_sample, 4),
                "speedup_vs_fast_sim": round(speedup, 0),
            })

            if stats["r2"] > best_r2:
                best_r2 = stats["r2"]
                best_model_name = mname
                best_model_obj = model
                best_preds[target] = preds

        # Always save PhysicsXGB for optimization & SHAP (and best model if different)
        phys_xgb = models["PhysicsXGB"]
        joblib.dump({"model": phys_xgb, "features": FEATURES}, models_dir / f"physics_xgb_{target}.joblib")
        if best_model_name != "PhysicsXGB":
            joblib.dump({"model": best_model_obj, "features": FEATURES}, models_dir / f"best_{target}.joblib")

        # Run SHAP on PhysicsXGB (or XGBoost if tree explainer needed)
        if target in ("reliability", "unmet_m3", "pumped_m3"):
            imp = save_shap_plot(phys_xgb, x_test, target, figs_dir)
            shap_tables.append(imp)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(ROOT / "data" / "processed" / "surrogate_metrics.csv", index=False)
    shap_df = pd.concat(shap_tables, ignore_index=True)
    shap_df.to_csv(ROOT / "data" / "processed" / "shap_importance.csv", index=False)

    # Parity plot for PhysicsXGB across 4 targets on held-out 2022-2024
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, target in zip(axes.ravel(), TARGETS):
        yt = test_df[target].to_numpy()
        # Reload PhysicsXGB predictions directly for consistent parity plot
        pxgb = joblib.load(models_dir / f"physics_xgb_{target}.joblib")["model"]
        yp = pxgb.predict(x_test)
        if target == "reliability":
            yp = np.clip(yp, 0.0, 1.0)
        else:
            yp = np.clip(yp, 0.0, None)
        st = evaluate_predictions(yt, yp)
        ax.scatter(yt, yp, s=12, alpha=0.55)
        lims = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
        ax.plot(lims, lims, "r--", lw=1)
        ax.set_xlabel(f"Physics Simulator ({target})")
        ax.set_ylabel(f"PhysicsXGB Surrogate ({target})")
        ax.set_title(f"{target} (R²={st['r2']:.4f}, NRMSE={st['nrmse_pct']:.2f}%)")
    plt.tight_layout()
    plt.savefig(figs_dir / "surrogate_parity_2022_2024.png", dpi=200)
    plt.close()

    print("\nHeld-out test (2022-2024, n=450) surrogate benchmark:")
    print(metrics_df.to_string(index=False))
    print("\nTop 8 SHAP drivers for reliability & unmet_m3:")
    for tgt in ("reliability", "unmet_m3", "pumped_m3"):
        print(f"\n-- {tgt} --")
        print(shap_df[shap_df["target"] == tgt].head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
