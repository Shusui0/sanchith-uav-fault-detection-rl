"""Project 1 (Sanchith_S_Hallinar): Fixed-wing UAV fault detection + safe-landing RL.

Single entry point: `python src/run.py`
Strict rules enforced:
- Split strictly by whole flight (GroupKFold / StratifiedGroupKFold); never random rows.
- Imputation and scaling fit strictly on training flights only inside CV and final train.
- Test flights held out and evaluated only once at the end.
- Uses RTX 4060 GPU for XGBoost (`device="cuda"`) and PyTorch ANN.
- 100-minute hard timer, 15-trial Optuna early stopping, checkpoints + run log.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import optuna
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from rl_landing import run_rl_experiment


optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
MAX_TRAIN_SECONDS = 100 * 60
PATIENCE_TRIALS = 15
GRID_DT_NS = 250_000_000   # 0.25s (4 Hz)
WINDOW_STEPS = 8           # 2.0s causal window
STRIDE_STEPS = 2           # 0.5s stride


class OptunaEarlyStopper:
    """Stop Optuna study after `patience` consecutive trials with no improvement."""

    def __init__(self, patience: int = PATIENCE_TRIALS, deadline: float | None = None) -> None:
        self.patience = patience
        self.deadline = deadline
        self.best_value: float | None = None
        self.no_improve = 0

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            study.stop()
            return
        if trial.value is None:
            return
        if self.best_value is None or trial.value > self.best_value + 1e-6:
            self.best_value = trial.value
            self.no_improve = 0
        else:
            self.no_improve += 1
        if self.no_improve >= self.patience:
            study.stop()


class FaultANN(nn.Module):
    """PyTorch binary MLP for UAV sliding-window fault detection."""

    def __init__(self, in_dim: int, h1: int, h2: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def log_event(log_path: Path, event: dict) -> None:
    event["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def check_gpu() -> str:
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception as exc:
        smi = f"nvidia-smi unavailable ({exc})"
    return f"{smi} | torch.cuda.is_available={torch.cuda.is_available()}"


def _read_topic(fdir: Path, flight: str, suffix: str, cols: dict[str, str]) -> pd.DataFrame:
    df = pd.read_csv(fdir / f"{flight}-{suffix}", usecols=["%time", *cols.keys()])
    df = df.rename(columns=cols).sort_values("%time").drop_duplicates(subset=["%time"])
    return df


def _extract_flight_windows(fdir: Path, flight: str, flight_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], dict]:
    """Align flight telemetry causally onto 0.25s grid and extract 2.0s sliding windows."""
    # Determine ground truth failure onset timestamp
    fail_csvs = sorted(glob.glob(str(fdir / "*failure_status*.csv")))
    fault_times = []
    fault_sources = []
    for fc in fail_csvs:
        fdf = pd.read_csv(fc)
        if len(fdf) > 0:
            nz = fdf[fdf["field.data"] != 0]
            if len(nz) > 0:
                fault_times.append(int(nz["%time"].iloc[0]))
                fault_sources.append(Path(fc).name.split("failure_status-")[-1].replace(".csv", ""))

    fault_start_ns = min(fault_times) if fault_times else None
    fault_category = "+".join(sorted(set(fault_sources))) if fault_sources else "no_failure"

    imu = _read_topic(
        fdir, flight, "mavros-imu-data.csv",
        {
            "field.angular_velocity.x": "ang_vx",
            "field.angular_velocity.y": "ang_vy",
            "field.angular_velocity.z": "ang_vz",
            "field.linear_acceleration.x": "acc_x",
            "field.linear_acceleration.y": "acc_y",
            "field.linear_acceleration.z": "acc_z",
        },
    )
    roll = _read_topic(fdir, flight, "mavros-nav_info-roll.csv", {"field.commanded": "roll_cmd", "field.measured": "roll_meas"})
    pitch = _read_topic(fdir, flight, "mavros-nav_info-pitch.csv", {"field.commanded": "pitch_cmd", "field.measured": "pitch_meas"})
    yaw = _read_topic(fdir, flight, "mavros-nav_info-yaw.csv", {"field.commanded": "yaw_cmd", "field.measured": "yaw_meas"})
    aspd = _read_topic(fdir, flight, "mavros-nav_info-airspeed.csv", {"field.commanded": "aspd_cmd", "field.measured": "aspd_meas"})
    errs = _read_topic(
        fdir, flight, "mavros-nav_info-errors.csv",
        {"field.alt_error": "alt_err", "field.aspd_error": "aspd_err", "field.xtrack_error": "xtrack_err"},
    )
    vfr = _read_topic(
        fdir, flight, "mavros-vfr_hud.csv",
        {"field.airspeed": "vfr_aspd", "field.groundspeed": "vfr_gspd", "field.throttle": "throttle", "field.altitude": "alt", "field.climb": "climb"},
    )
    rc = _read_topic(
        fdir, flight, "mavros-rc-out.csv",
        {"field.channels0": "rc0", "field.channels1": "rc1", "field.channels2": "rc2", "field.channels3": "rc3"},
    )

    t_start = max(df["%time"].iloc[0] for df in (imu, roll, pitch, yaw, aspd, errs, vfr, rc))
    t_end = min(df["%time"].iloc[-1] for df in (imu, roll, pitch, yaw, aspd, errs, vfr, rc))
    grid_t = np.arange(t_start, t_end + 1, GRID_DT_NS, dtype=np.int64)
    merged = pd.DataFrame({"%time": grid_t})

    for topic_df in (imu, roll, pitch, yaw, aspd, errs, vfr, rc):
        merged = pd.merge_asof(merged, topic_df, on="%time", direction="backward")

    merged["roll_track_err"] = merged["roll_cmd"] - merged["roll_meas"]
    merged["pitch_track_err"] = merged["pitch_cmd"] - merged["pitch_meas"]
    merged["aspd_track_err"] = merged["aspd_cmd"] - merged["aspd_meas"]
    # Circular yaw tracking error in degrees/radians normalized via wrapped diff
    yaw_diff = merged["yaw_cmd"] - merged["yaw_meas"]
    merged["yaw_sin_err"] = np.sin(np.deg2rad(yaw_diff)) if merged["yaw_meas"].abs().max() > 10 else np.sin(yaw_diff)
    merged["gspd_aspd_diff"] = merged["vfr_gspd"] - merged["vfr_aspd"]

    channels = [c for c in merged.columns if c != "%time"]
    feat_names: list[str] = []
    for ch in channels:
        feat_names.extend([f"{ch}_mean", f"{ch}_std", f"{ch}_min", f"{ch}_max", f"{ch}_delta"])

    vals = merged[channels].ffill().to_numpy(dtype=np.float32)
    times = merged["%time"].to_numpy(dtype=np.int64)

    X_list, y_list, g_list, rel_list = [], [], [], []
    for end_idx in range(WINDOW_STEPS - 1, len(times), STRIDE_STEPS):
        w = vals[end_idx - WINDOW_STEPS + 1 : end_idx + 1]
        vec = np.concatenate([
            w.mean(axis=0),
            w.std(axis=0),
            w.min(axis=0),
            w.max(axis=0),
            w[-1] - w[0],
        ])
        t_ns = int(times[end_idx])
        label = 1 if (fault_start_ns is not None and t_ns >= fault_start_ns) else 0
        rel_s = ((t_ns - fault_start_ns) / 1e9) if fault_start_ns is not None else np.nan
        X_list.append(vec)
        y_list.append(label)
        g_list.append(flight_idx)
        rel_list.append(rel_s)

    meta = {
        "flight": flight,
        "fault_category": fault_category,
        "has_fault": int(fault_start_ns is not None),
        "n_windows": len(y_list),
        "n_fault_windows": int(sum(y_list)),
        "duration_s": round((t_end - t_start) / 1e9, 2),
    }
    X_arr = np.asarray(X_list, dtype=np.float32) if X_list else np.empty((0, len(feat_names)), dtype=np.float32)
    return (
        X_arr,
        np.asarray(y_list, dtype=np.int64),
        np.asarray(g_list, dtype=np.int64),
        np.asarray(rel_list, dtype=np.float64),
        feat_names,
        meta,
    )


def load_alfa_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """Load extracted ALFA processed flights into grouped sliding-window arrays."""
    proc_dir = data_dir / "processed"
    if not proc_dir.exists():
        zip_path = data_dir / "processed.zip"
        if not zip_path.exists():
            raise FileNotFoundError(f"Missing ALFA dataset in {data_dir}. Place processed.zip or processed/ there.")
        import zipfile
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(data_dir)

    cache_file = data_dir / "alfa_windows_cache.npz"
    meta_file = data_dir / "alfa_flights_meta.csv"
    if cache_file.exists() and meta_file.exists():
        with np.load(cache_file, allow_pickle=False) as d:
            X = d["X"]
            y = d["y"]
            groups = d["groups"]
            rel_s = d["rel_s"]
        feat_names = json.loads((data_dir / "alfa_feat_names.json").read_text())
        meta_df = pd.read_csv(meta_file)
        return X, y, groups, rel_s, feat_names, meta_df

    flights = sorted(
        d.name for d in proc_dir.iterdir()
        if d.is_dir() and "no_ground_truth" not in d.name
    )
    Xs, ys, gs, rs, metas = [], [], [], [], []
    feat_names: list[str] = []
    for idx, f in enumerate(flights):
        X_f, y_f, g_f, r_f, fn, meta = _extract_flight_windows(proc_dir / f, f, idx)
        feat_names = fn
        Xs.append(X_f)
        ys.append(y_f)
        gs.append(g_f)
        rs.append(r_f)
        metas.append(meta)

    X = np.vstack(Xs)
    y = np.concatenate(ys)
    groups = np.concatenate(gs)
    rel_s = np.concatenate(rs)
    meta_df = pd.DataFrame(metas)

    np.savez_compressed(cache_file, X=X, y=y, groups=groups, rel_s=rel_s)
    (data_dir / "alfa_feat_names.json").write_text(json.dumps(feat_names))
    meta_df.to_csv(meta_file, index=False)
    return X, y, groups, rel_s, feat_names, meta_df


def split_flights(meta_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic whole-flight train/test split stratified by fault category."""
    rng = np.random.default_rng(SEED)
    test_ids = []
    for _cat, grp in meta_df.groupby("fault_category"):
        ids = grp.index.to_numpy()
        n_test = max(1, int(round(0.2 * len(ids)))) if len(ids) >= 2 else 0
        if n_test > 0:
            chosen = rng.choice(ids, size=n_test, replace=False)
            test_ids.extend(chosen.tolist())
    test_flight_ids = np.array(sorted(test_ids), dtype=np.int64)
    train_flight_ids = np.array([i for i in range(len(meta_df)) if i not in set(test_ids)], dtype=np.int64)
    return train_flight_ids, test_flight_ids


def train_ann_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    h1: int,
    h2: int,
    dropout: float,
    lr: float,
    max_epochs: int = 30,
    patience: int = 5,
) -> tuple[FaultANN, float, int]:
    """Train PyTorch binary ANN on GPU with early stopping on validation F1."""
    torch.manual_seed(SEED)
    n_pos = max(1, int((y_tr == 1).sum()))
    n_neg = max(1, int((y_tr == 0).sum()))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32)))
    loader = DataLoader(ds, batch_size=256, shuffle=True, drop_last=len(X_tr) > 256)
    X_va_t = torch.from_numpy(X_va).to(device)

    net = FaultANN(X_tr.shape[1], h1, h2, dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_f1 = -1.0
    best_epoch = 1
    best_state = None
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        net.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            probs = torch.sigmoid(net(X_va_t)).cpu().numpy()
        preds = (probs >= 0.5).astype(np.int64)
        f1 = float(f1_score(y_va, preds, zero_division=0))
        if f1 > best_f1 + 1e-4:
            best_f1 = f1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return net, best_f1, best_epoch


def predict_ann(net: FaultANN, X: np.ndarray, device: torch.device) -> np.ndarray:
    net.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), 1024):
            xb = torch.from_numpy(X[start : start + 1024]).to(device)
            probs = torch.sigmoid(net(xb)).cpu().numpy()
            preds.append((probs >= 0.5).astype(np.int64))
    return np.concatenate(preds) if preds else np.empty(0, dtype=np.int64)


def compute_detection_delays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    rel_s: np.ndarray,
    meta_df: pd.DataFrame,
    test_flight_ids: np.ndarray,
) -> dict:
    """Compute per-flight detection delay (s) and no-failure false alarm rate."""
    delays = []
    undetected = 0
    total_fault_flights = 0
    fa_rates = []

    for fid in test_flight_ids:
        mask = groups == fid
        has_fault = int(meta_df.loc[fid, "has_fault"]) == 1
        yp = y_pred[mask]
        rs = rel_s[mask]

        if not has_fault:
            fa_rates.append(float((yp == 1).mean()))
        else:
            total_fault_flights += 1
            post_mask = rs >= 0.0
            pre_mask = rs < 0.0
            if pre_mask.any():
                fa_rates.append(float((yp[pre_mask] == 1).mean()))
            detected_post = rs[post_mask & (yp == 1)]
            if len(detected_post) > 0:
                delays.append(float(detected_post[0]))
            else:
                undetected += 1

    return {
        "fault_flights_detected": f"{total_fault_flights - undetected}/{total_fault_flights}",
        "mean_delay_s": round(float(np.mean(delays)), 3) if delays else None,
        "median_delay_s": round(float(np.median(delays)), 3) if delays else None,
        "max_delay_s": round(float(np.max(delays)), 3) if delays else None,
        "pre_or_normal_false_alarm_rate": round(float(np.mean(fa_rates)), 4) if fa_rates else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanchith_S_Hallinar: UAV Fault Detection + Landing RL")
    parser.add_argument("--no-resume", action="store_true", help="Ignore checkpoint and retrain")
    args = parser.parse_args()

    t0 = time.monotonic()
    deadline = t0 + MAX_TRAIN_SECONDS

    root_dir = Path(__file__).resolve().parent.parent
    data_dir = root_dir / "data"
    models_dir = root_dir / "models"
    results_dir = root_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "run_log.jsonl"
    ckpt_path = results_dir / "checkpoint.json"

    if args.no_resume and ckpt_path.exists():
        ckpt_path.unlink()

    gpu_info = check_gpu()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"GPU check: {gpu_info} | device={device}")
    log_event(log_path, {"stage": "startup", "gpu": gpu_info, "device": str(device), "budget_minutes": 100})

    X, y, groups, rel_s, feat_names, meta_df = load_alfa_dataset(data_dir)
    train_flight_ids, test_flight_ids = split_flights(meta_df)
    assert set(train_flight_ids).isdisjoint(set(test_flight_ids)), "Flight split leakage!"

    tr_mask = np.isin(groups, train_flight_ids)
    te_mask = np.isin(groups, test_flight_ids)

    X_train_all, y_train_all, g_train_all = X[tr_mask], y[tr_mask], groups[tr_mask]
    X_test, y_test, g_test, rel_test = X[te_mask], y[te_mask], groups[te_mask], rel_s[te_mask]

    data_info = {
        "labeled_flights": int(len(meta_df)),
        "train_flights": int(len(train_flight_ids)),
        "test_flights": int(len(test_flight_ids)),
        "train_windows": int(len(y_train_all)),
        "train_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y_train_all, return_counts=True))},
        "test_windows": int(len(y_test)),
        "test_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
        "num_features": len(feat_names),
    }
    print("Dataset check:", json.dumps(data_info, indent=2))
    log_event(log_path, {"stage": "data_check", **data_info})

    # Precompute 5-fold StratifiedGroupKFold indices + fold-specific train-only scaled arrays (zero leakage)
    cv = StratifiedGroupKFold(n_splits=5)
    folds = []
    for f_tr_idx, f_va_idx in cv.split(X_train_all, y_train_all, g_train_all):
        assert set(g_train_all[f_tr_idx]).isdisjoint(set(g_train_all[f_va_idx])), "CV flight leakage!"
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        X_ftr = sc.fit_transform(imp.fit_transform(X_train_all[f_tr_idx])).astype(np.float32)
        X_fva = sc.transform(imp.transform(X_train_all[f_va_idx])).astype(np.float32)
        folds.append((X_ftr, y_train_all[f_tr_idx], X_fva, y_train_all[f_va_idx]))

    # Final full-train preprocessor (fit strictly on all 37 train flights, never test)
    final_imp = SimpleImputer(strategy="median")
    final_sc = StandardScaler()
    X_train_final = final_sc.fit_transform(final_imp.fit_transform(X_train_all)).astype(np.float32)
    X_test_final = final_sc.transform(final_imp.transform(X_test)).astype(np.float32)
    joblib.dump({"imputer": final_imp, "scaler": final_sc, "feature_names": feat_names}, models_dir / "preprocess.joblib")

    checkpoint = {}
    if ckpt_path.exists() and not args.no_resume:
        checkpoint = json.loads(ckpt_path.read_text())

    test_predictions: dict[str, np.ndarray] = {}
    cv_metrics: dict[str, dict] = {}

    def _run_cv_sklearn_or_xgb(model_name: str, builder_fn, max_trials: int = 30) -> None:
        save_path = models_dir / f"{model_name}.joblib"
        if model_name in checkpoint.get("completed", {}) and save_path.exists():
            print(f"[Resume] Loading cached {model_name}")
            model = joblib.load(save_path)
            cv_metrics[model_name] = checkpoint["completed"][model_name]
            test_predictions[model_name] = model.predict(X_test_final)
            return
        if time.monotonic() >= deadline:
            return

        t_m = time.monotonic()

        def objective(trial: optuna.Trial) -> float:
            f1s, recs = [], []
            for X_ftr, y_ftr, X_fva, y_fva in folds:
                clf = builder_fn(trial, y_ftr)
                clf.fit(X_ftr, y_ftr)
                preds = clf.predict(X_fva)
                f1s.append(f1_score(y_fva, preds, zero_division=0))
                recs.append(recall_score(y_fva, preds, zero_division=0))
            trial.set_user_attr("mean_recall", float(np.mean(recs)))
            return float(np.mean(f1s))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=max_trials, callbacks=[OptunaEarlyStopper(PATIENCE_TRIALS, deadline)])
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            raise RuntimeError(f"No completed trials for {model_name}")

        best_trial = study.best_trial
        final_model = builder_fn(optuna.trial.FixedTrial(best_trial.params), y_train_all)
        final_model.fit(X_train_final, y_train_all)
        joblib.dump(final_model, save_path)

        test_predictions[model_name] = final_model.predict(X_test_final)
        elapsed = round(time.monotonic() - t_m, 2)
        rec = {
            "cv_f1": round(float(best_trial.value), 4),
            "cv_recall": round(float(best_trial.user_attrs["mean_recall"]), 4),
            "elapsed_sec": elapsed,
            "n_trials": len(study.trials),
            "best_params": best_trial.params,
        }
        cv_metrics[model_name] = rec
        checkpoint.setdefault("completed", {})[model_name] = rec
        ckpt_path.write_text(json.dumps(checkpoint, indent=2))
        log_event(log_path, {"stage": "train", "model": model_name, **rec})
        print(f"{model_name:14s} | CV F1: {rec['cv_f1']:.4f} | CV Recall: {rec['cv_recall']:.4f} | trials: {rec['n_trials']} | {elapsed}s")

    def build_dt(trial, _y):
        return DecisionTreeClassifier(
            max_depth=trial.suggest_int("max_depth", 2, 14),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 30),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 25),
            class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
            random_state=SEED,
        )

    def build_knn(trial, _y):
        return KNeighborsClassifier(
            n_neighbors=trial.suggest_int("n_neighbors", 3, 21, step=2),
            weights=trial.suggest_categorical("weights", ["uniform", "distance"]),
            metric=trial.suggest_categorical("metric", ["euclidean", "manhattan"]),
            n_jobs=-1,
        )

    def build_rf(trial, _y):
        return RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 50, 300, step=50),
            max_depth=trial.suggest_int("max_depth", 4, 18),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 20),
            class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
            n_jobs=-1,
            random_state=SEED,
        )

    def build_xgb(trial, y_ftr):
        pos = max(1, int((y_ftr == 1).sum()))
        neg = max(1, int((y_ftr == 0).sum()))
        use_bal = trial.suggest_categorical("use_pos_weight", [True, False])
        return XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 80, 400, step=40),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 9),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 12),
            scale_pos_weight=(neg / pos) if use_bal else 1.0,
            tree_method="hist",
            device="cuda" if torch.cuda.is_available() else "cpu",
            eval_metric="logloss",
            random_state=SEED,
        )

    _run_cv_sklearn_or_xgb("DecisionTree", build_dt, max_trials=30)
    _run_cv_sklearn_or_xgb("KNN", build_knn, max_trials=25)
    _run_cv_sklearn_or_xgb("RandomForest", build_rf, max_trials=25)
    _run_cv_sklearn_or_xgb("XGBoost", build_xgb, max_trials=30)

    # PyTorch GPU ANN
    ann_name = "ANN"
    ann_path = models_dir / "ANN.pt"
    if ann_name in checkpoint.get("completed", {}) and ann_path.exists():
        print(f"[Resume] Loading cached {ann_name}")
        ckpt = torch.load(ann_path, map_location=device, weights_only=True)
        bp = ckpt["best_params"]
        net = FaultANN(X_train_final.shape[1], bp["h1"], bp["h2"], bp["dropout"]).to(device)
        net.load_state_dict(ckpt["state_dict"])
        cv_metrics[ann_name] = checkpoint["completed"][ann_name]
        test_predictions[ann_name] = predict_ann(net, X_test_final, device)
    elif time.monotonic() < deadline:
        t_m = time.monotonic()

        def ann_obj(trial: optuna.Trial) -> float:
            h1 = trial.suggest_categorical("h1", [64, 128, 256])
            h2 = trial.suggest_categorical("h2", [32, 64, 128])
            dropout = trial.suggest_float("dropout", 0.1, 0.45)
            lr = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
            f1s, recs, eps = [], [], []
            for X_ftr, y_ftr, X_fva, y_fva in folds:
                net, f1_val, best_ep = train_ann_fold(X_ftr, y_ftr, X_fva, y_fva, device, h1, h2, dropout, lr, max_epochs=25, patience=4)
                preds = predict_ann(net, X_fva, device)
                f1s.append(f1_val)
                recs.append(recall_score(y_fva, preds, zero_division=0))
                eps.append(best_ep)
            trial.set_user_attr("mean_recall", float(np.mean(recs)))
            trial.set_user_attr("mean_epochs", int(round(np.mean(eps))))
            return float(np.mean(f1s))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(ann_obj, n_trials=20, callbacks=[OptunaEarlyStopper(PATIENCE_TRIALS, deadline)])
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            raise RuntimeError(f"No completed trials for {ann_name}")
        bt = study.best_trial
        bp = bt.params
        n_ep = max(5, int(bt.user_attrs["mean_epochs"]))

        # Train final ANN on all 37 train flights for CV-selected epoch count
        torch.manual_seed(SEED)
        n_pos = max(1, int((y_train_all == 1).sum()))
        n_neg = max(1, int((y_train_all == 0).sum()))
        pos_w = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_train_final), torch.from_numpy(y_train_all.astype(np.float32))),
            batch_size=256,
            shuffle=True,
            drop_last=len(X_train_final) > 256,
        )
        net = FaultANN(X_train_final.shape[1], bp["h1"], bp["h2"], bp["dropout"]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=bp["lr"], weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        for _ in range(n_ep):
            net.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss_fn(net(xb), yb).backward()
                opt.step()

        torch.save({"state_dict": net.state_dict(), "best_params": bp, "epochs": n_ep}, ann_path)
        test_predictions[ann_name] = predict_ann(net, X_test_final, device)
        elapsed = round(time.monotonic() - t_m, 2)
        rec = {
            "cv_f1": round(float(bt.value), 4),
            "cv_recall": round(float(bt.user_attrs["mean_recall"]), 4),
            "elapsed_sec": elapsed,
            "n_trials": len(study.trials),
            "best_params": {**bp, "epochs": n_ep},
        }
        cv_metrics[ann_name] = rec
        checkpoint.setdefault("completed", {})[ann_name] = rec
        ckpt_path.write_text(json.dumps(checkpoint, indent=2))
        log_event(log_path, {"stage": "train", "model": ann_name, **rec})
        print(f"{ann_name:14s} | CV F1: {rec['cv_f1']:.4f} | CV Recall: {rec['cv_recall']:.4f} | trials: {rec['n_trials']} | {elapsed}s")

    # Single final evaluation on 9 held-out test flights
    rows = []
    for name, preds in test_predictions.items():
        d_info = compute_detection_delays(y_test, preds, g_test, rel_test, meta_df, test_flight_ids)
        rows.append({
            "Model": name,
            "CV_F1": cv_metrics[name]["cv_f1"],
            "CV_Recall": cv_metrics[name]["cv_recall"],
            "Test_Recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "Test_Precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "Test_F1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "Test_Accuracy": round(float(accuracy_score(y_test, preds)), 4),
            **d_info,
        })

    if not rows:
        raise RuntimeError("No models completed before deadline.")
    metrics_df = pd.DataFrame(rows).sort_values("Test_F1", ascending=False)
    metrics_df.to_csv(results_dir / "metrics_table.csv", index=False)
    print("\n=== Final Held-Out Test Flight Results (Evaluated Once) ===")
    print(metrics_df.to_string(index=False))

    # Plot 1: Test F1 & Recall comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    melted = metrics_df.melt(id_vars="Model", value_vars=["Test_Recall", "Test_F1", "Test_Precision"])
    sns.barplot(data=melted, x="Model", y="value", hue="variable", ax=ax)
    ax.set_ylim(0, 1.02)
    ax.set_title("UAV Fault Detection on Held-Out Test Flights (CMU ALFA)")
    ax.set_ylabel("Score")
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Confusion matrices
    n_m = len(test_predictions)
    fig, axes = plt.subplots(1, n_m, figsize=(3.6 * n_m, 3.6))
    if n_m == 1:
        axes = [axes]
    for ax, (name, preds) in zip(axes, test_predictions.items()):
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Normal", "Fault"], yticklabels=["Normal", "Fault"], ax=ax, cbar=False)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # Plot 3: Detection delay bar plot
    fig, ax = plt.subplots(figsize=(7.5, 4))
    delay_vals = metrics_df["mean_delay_s"].fillna(0.0)
    ax.bar(metrics_df["Model"], delay_vals, color="#ff7f0e")
    ax.set_title("Mean Fault Detection Delay on Held-Out Test Flights (Lower is Better)")
    ax.set_ylabel("Seconds after fault onset")
    fig.tight_layout()
    fig.savefig(results_dir / "detection_delay.png", dpi=150)
    plt.close(fig)

    # Plot 4: Top features from XGBoost or RandomForest
    tree_name = "XGBoost" if (models_dir / "XGBoost.joblib").exists() else "RandomForest"
    if (models_dir / f"{tree_name}.joblib").exists():
        tmodel = joblib.load(models_dir / f"{tree_name}.joblib")
        imp = tmodel.feature_importances_
        top_idx = np.argsort(imp)[-15:]
        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.barh([feat_names[i] for i in top_idx], imp[top_idx], color="#1f77b4")
        ax.set_title(f"Top 15 UAV Telemetry Features ({tree_name})")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(results_dir / "feature_importance.png", dpi=150)
        plt.close(fig)

    # RL landing simulation
    rl_summary = run_rl_experiment(results_dir)
    total_sec = round(time.monotonic() - t0, 2)
    (results_dir / "run_summary.json").write_text(json.dumps({
        "data_info": data_info,
        "test_flights": meta_df.loc[test_flight_ids, ["flight", "fault_category", "n_windows", "n_fault_windows"]].to_dict(orient="records"),
        "rl": rl_summary,
        "total_runtime_seconds": total_sec,
    }, indent=2))
    log_event(log_path, {"stage": "complete", "total_runtime_seconds": total_sec})
    print(f"\nCompleted Project 1 in {total_sec}s. Results saved to {results_dir}")


if __name__ == "__main__":
    main()
