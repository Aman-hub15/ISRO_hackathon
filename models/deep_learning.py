from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

MIN_TRAIN_ROWS = 10_000
MIN_SATELLITE_COMPLETENESS = 0.70
SEED = 42


@dataclass
class GateResult:
    passed: bool
    criteria: dict = field(default_factory=dict)
    recommendation: str = ""

    def report(self) -> str:
        lines = ["=" * 68, "DEEP LEARNING GATE", "=" * 68]
        for name, info in self.criteria.items():
            mark = "PASS" if info["passed"] else "FAIL"
            lines.append(f"  [{mark}] {name}")
            lines.append(f"         {info['detail']}")
        lines.append("=" * 68)
        lines.append("VERDICT: " + ("gate open" if self.passed else "gate closed"))
        lines.append(self.recommendation)
        return "\n".join(lines)


def check_gate(df: pd.DataFrame, target: str, architecture: str = "mlp",
               models_dir: str | Path = "outputs/models",
               hypothesis: str | None = None) -> GateResult:
    criteria: dict = {}

    rows = int(df[target].notna().sum()) if target in df.columns else 0
    criteria["1. sample size > 10,000"] = {
        "passed": rows > MIN_TRAIN_ROWS,
        "detail": (f"{rows} labelled rows for '{target}'. "
                   + ("Sufficient." if rows > MIN_TRAIN_ROWS else
                      f"Need > {MIN_TRAIN_ROWS}. Below this, gradient-boosted "
                      f"trees match or beat neural networks on tabular data. "
                      f"Reach it with Tier 2 (3 years) or 60+ stations.")),
    }

    tuned_marker = Path(models_dir) / target / "tuning_report.json"
    comparison = Path(models_dir) / target / "comparison_grouped.csv"
    has_baseline = comparison.exists()
    is_tuned = tuned_marker.exists()
    criteria["2. gradient boosting tuned and plateaued"] = {
        "passed": is_tuned,
        "detail": (f"tuning_report.json {'found' if is_tuned else 'NOT found'} "
                   f"at {tuned_marker}. "
                   + ("" if is_tuned else
                      "Run a hyperparameter search on hist_gbr/xgboost first - "
                      "'deep learning did better' may only mean the baseline "
                      "was untuned. "))
                  + (f"Baseline comparison present: {comparison.name}."
                     if has_baseline else "No baseline comparison found."),
    }

    sat_cols = [c for c in ("no2_col", "hcho_col", "co_col", "aod_055")
                if c in df.columns]
    completeness = (float(df[sat_cols].notna().all(axis=1).mean())
                    if sat_cols else 0.0)
    needs_sequences = architecture in ("lstm", "cnn_lstm")
    criteria["3. satellite completeness > 70% (sequence models)"] = {
        "passed": (not needs_sequences) or completeness > MIN_SATELLITE_COMPLETENESS,
        "detail": (f"{100 * completeness:.1f}% of rows have ALL satellite inputs. "
                   + ("Not required for this architecture."
                      if not needs_sequences else
                      f"An LSTM needs contiguous sequences; below "
                      f"{100 * MIN_SATELLITE_COMPLETENESS:.0f}% you would impute "
                      f"the predictor you are trying to exploit, and the model "
                      f"will learn the imputation artefact.")),
    }

    needs_patches = architecture in ("cnn", "cnn_lstm")
    patch_dir = Path("data/intermediate/patches")
    has_patches = patch_dir.exists() and any(patch_dir.iterdir()) if patch_dir.exists() else False
    criteria["4. spatial patches exported (CNN only)"] = {
        "passed": (not needs_patches) or has_patches,
        "detail": ("Not required for this architecture." if not needs_patches else
                   f"{'Found' if has_patches else 'NOT found'} patches in "
                   f"{patch_dir}. A CNN needs a pixel patch per station-day "
                   f"instead of one radius mean: a new GEE export, ~1000x the "
                   f"volume, and it must be shown to add signal first."),
    }

    criteria["5. a specific hypothesis"] = {
        "passed": bool(hypothesis and len(hypothesis.strip()) > 30),
        "detail": (f"Stated: \"{hypothesis}\"" if hypothesis else
                   "None supplied. Pass --hypothesis with a falsifiable claim "
                   "about what the architecture captures that trees cannot. "
                   "'It is more advanced' is not a hypothesis."),
    }

    passed = all(c["passed"] for c in criteria.values())
    if passed:
        recommendation = (
            "All criteria met. Training is scientifically justified. Still "
            "report the comparison against the tuned tree baseline under the "
            "SAME grouped CV split, in original units.")
    else:
        failed = [k for k, v in criteria.items() if not v["passed"]]
        recommendation = (
            f"Criteria not met: {failed}\n"
            "RECOMMENDATION: do not train deep models yet. Report this gate in "
            "the methodology as a justified decision. If you want one entry for "
            "completeness, add the small MLP already in models/zoo.py via "
            "--include-mlp and let it lose fairly in the comparison table - that "
            "is itself a publishable result at this sample size.")

    return GateResult(passed, criteria, recommendation)


def build_mlp_torch(n_features: int, hidden=(128, 64, 32), dropout: float = 0.2):
    import torch.nn as nn

    layers: list = []
    prev = n_features
    for width in hidden:
        layers += [nn.Linear(prev, width), nn.BatchNorm1d(width),
                   nn.ReLU(), nn.Dropout(dropout)]
        prev = width
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


class LSTMRegressor:
    def __init__(self, n_features: int, sequence_length: int = 7,
                 hidden_size: int = 64, num_layers: int = 2,
                 dropout: float = 0.2) -> None:
        import torch.nn as nn

        self.sequence_length = sequence_length
        self.n_features = n_features

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lstm = nn.LSTM(n_features, hidden_size, num_layers,
                                    batch_first=True,
                                    dropout=dropout if num_layers > 1 else 0.0)
                self.head = nn.Sequential(
                    nn.Linear(hidden_size, 32), nn.ReLU(),
                    nn.Dropout(dropout), nn.Linear(32, 1))

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :])

        self.net = _Net()

    @staticmethod
    def build_sequences(df: pd.DataFrame, features: list[str], target: str,
                        sequence_length: int = 7,
                        max_gap_days: int = 1) -> tuple[np.ndarray, np.ndarray, list]:
        work = df.sort_values(["station_id", "date"]).copy()
        work["_d"] = pd.to_datetime(work["date"])

        X_list, y_list, meta = [], [], []
        for station, grp in work.groupby("station_id"):
            grp = grp.reset_index(drop=True)
            values = grp[features].values
            targets = grp[target].values
            dates = grp["_d"].values

            for end in range(sequence_length - 1, len(grp)):
                start = end - sequence_length + 1
                window_dates = dates[start:end + 1]
                gaps = np.diff(window_dates).astype("timedelta64[D]").astype(int)
                if gaps.size and gaps.max() > max_gap_days:
                    continue
                window = values[start:end + 1]
                if not np.isfinite(window).all() or not np.isfinite(targets[end]):
                    continue
                X_list.append(window)
                y_list.append(targets[end])
                meta.append({"station_id": station,
                             "date": pd.Timestamp(dates[end]).date()})

        if not X_list:
            LOGGER.error("Zero usable sequences of length %d. This is the "
                         "missingness problem criterion 3 describes, made "
                         "concrete.", sequence_length)
            return np.empty((0, sequence_length, len(features))), np.empty(0), []

        X = np.stack(X_list)
        y = np.asarray(y_list, dtype=float)
        LOGGER.info("Built %d sequences of length %d from %d rows (%.1f%% yield). "
                    "The shortfall is discarded gap-spanning windows.",
                    len(X), sequence_length, len(work),
                    100 * len(X) / max(len(work), 1))
        return X, y, meta


def train_mlp(df: pd.DataFrame, target: str, features: list[str],
              scheme: str = "grouped", epochs: int = 300,
              batch_size: int = 64, lr: float = 1e-3,
              patience: int = 30) -> tuple[pd.DataFrame, dict]:
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        LOGGER.error("PyTorch not installed. pip install torch")
        return pd.DataFrame(), {"error": "torch not installed"}

    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    from src.models.metrics import evaluate
    from src.models.splitters import SCHEMES, audit_split

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    work = df.dropna(subset=[target]).reset_index(drop=True)
    X_all = work[features]
    y_all = work[target].values.astype(float)

    splitter = SCHEMES[scheme](work, n_splits=5)
    folds = list(splitter.split(X_all, y_all))
    LOGGER.info("MLP under '%s' CV: %d folds", scheme, len(folds))
    LOGGER.info("Fold-1 audit: %s", json.dumps(audit_split(work, *folds[0]),
                                               default=str))

    oof = np.full(len(work), np.nan)
    for k, (tr, te) in enumerate(folds):
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(imputer.fit_transform(X_all.iloc[tr]))
        Xte = scaler.transform(imputer.transform(X_all.iloc[te]))

        ytr = np.log1p(np.clip(y_all[tr], 0, None))

        model = build_mlp_torch(Xtr.shape[1])
        optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = torch.nn.SmoothL1Loss()
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, patience=10,
                                                           factor=0.5)

        n_val = max(1, int(0.15 * len(tr)))
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(len(tr))
        val_idx, fit_idx = perm[:n_val], perm[n_val:]

        loader = DataLoader(
            TensorDataset(torch.tensor(Xtr[fit_idx], dtype=torch.float32),
                          torch.tensor(ytr[fit_idx], dtype=torch.float32).unsqueeze(1)),
            batch_size=batch_size, shuffle=True)
        Xval = torch.tensor(Xtr[val_idx], dtype=torch.float32)
        yval = torch.tensor(ytr[val_idx], dtype=torch.float32).unsqueeze(1)

        best, best_state, bad = float("inf"), None, 0
        for epoch in range(epochs):
            model.train()
            for xb, yb in loader:
                optim.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                optim.step()
            model.eval()
            with torch.no_grad():
                vloss = float(loss_fn(model(Xval), yval))
            sched.step(vloss)
            if vloss < best - 1e-5:
                best, bad = vloss, 0
                best_state = {k2: v.clone() for k2, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    LOGGER.info("  fold %d: early stop at epoch %d (val %.4f)",
                                k, epoch, best)
                    break

        if best_state:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pred_log = model(torch.tensor(Xte, dtype=torch.float32)).numpy().ravel()
        oof[te] = np.clip(np.expm1(pred_log), 0, None)

    out = pd.DataFrame({
        "y_true": y_all, "pred_mlp_torch": oof,
        "station_id": work["station_id"].values, "date": work["date"].values,
    })
    ok = np.isfinite(oof)
    metrics = evaluate(y_all[ok], oof[ok])
    LOGGER.info("MLP (torch): RMSE=%.2f MAE=%.2f R2=%.3f r=%.3f",
                metrics["rmse"], metrics["mae"], metrics["r2"],
                metrics["pearson_r"])
    return out, metrics


def compare_against_trees(dl_metrics: dict, target: str,
                          models_dir: str | Path = "outputs/models",
                          scheme: str = "grouped") -> pd.DataFrame:
    path = Path(models_dir) / target / f"comparison_{scheme}.csv"
    if not path.exists():
        LOGGER.error("No tree baseline at %s; run models/train.py first.", path)
        return pd.DataFrame()

    trees = pd.read_csv(path, index_col=0)
    best_tree = trees["r2"].idxmax()
    row = {
        "deep_model": "mlp_torch",
        "deep_r2": dl_metrics.get("r2"),
        "deep_rmse": dl_metrics.get("rmse"),
        "best_tree": best_tree,
        "tree_r2": float(trees.loc[best_tree, "r2"]),
        "tree_rmse": float(trees.loc[best_tree, "rmse"]),
    }
    row["delta_r2"] = (row["deep_r2"] - row["tree_r2"]
                       if row["deep_r2"] is not None else None)
    row["verdict"] = ("deep learning helps" if (row["delta_r2"] or 0) > 0.02
                      else "no improvement - report the tree model")

    out = pd.DataFrame([row])
    LOGGER.info("=" * 60)
    LOGGER.info("DEEP vs TREES (%s, %s): deep R2=%.3f, best tree (%s) R2=%.3f, "
                "delta=%+.3f -> %s", target, scheme, row["deep_r2"] or float('nan'),
                best_tree, row["tree_r2"], row["delta_r2"] or float('nan'),
                row["verdict"])
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Gated deep learning for Phase 11.")
    p.add_argument("--master", default="data/processed/master_features.csv")
    p.add_argument("--target", default="pm25")
    p.add_argument("--architecture", default="mlp",
                   choices=["mlp", "lstm", "cnn", "cnn_lstm"])
    p.add_argument("--scheme", default="grouped")
    p.add_argument("--models-dir", default="outputs/models")
    p.add_argument("--hypothesis", default=None,
                   help="A falsifiable claim about what this architecture "
                        "captures that trees cannot.")
    p.add_argument("--check-only", action="store_true",
                   help="Evaluate the gate and stop.")
    p.add_argument("--force", action="store_true",
                   help="Train despite a closed gate. The report must then "
                        "state which criteria were unmet.")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    df = pd.read_csv(args.master)
    gate = check_gate(df, args.target, args.architecture, args.models_dir,
                      args.hypothesis)
    print(gate.report())

    outdir = Path(args.models_dir) / args.target
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "deep_learning_gate.json").write_text(
        json.dumps({"passed": gate.passed, "criteria": gate.criteria,
                    "recommendation": gate.recommendation,
                    "architecture": args.architecture}, indent=2))
    LOGGER.info("Gate report written to %s", outdir / "deep_learning_gate.json")

    if args.check_only:
        return 0
    if not gate.passed and not args.force:
        LOGGER.info("Gate closed; not training. Use --force to override, and "
                    "state the unmet criteria in the report if you do.")
        return 0

    from src.models.zoo import select_features
    features = select_features(df, args.target)

    if args.architecture != "mlp":
        LOGGER.error("Only 'mlp' training is implemented here. LSTM sequence "
                     "construction is available via "
                     "LSTMRegressor.build_sequences; CNN needs the patch "
                     "export described in criterion 4.")
        return 1

    oof, metrics = train_mlp(df, args.target, features, args.scheme,
                             epochs=args.epochs)
    if oof.empty:
        return 1
    oof.to_csv(outdir / f"oof_predictions_mlp_{args.scheme}.csv", index=False)
    comparison = compare_against_trees(metrics, args.target, args.models_dir,
                                       args.scheme)
    if not comparison.empty:
        comparison.to_csv(outdir / f"deep_vs_trees_{args.scheme}.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
