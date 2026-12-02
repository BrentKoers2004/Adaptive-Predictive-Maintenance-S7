import hashlib
import json
import shutil
from dataclasses import asdict
from datetime import datetime
from importlib import metadata
from pathlib import Path

import joblib
import polars as pl

from constants import DriftConfig, OnlineConfig, TrainConfig
from online import OnlineModelResult, OnlineRunResult
from training import RunResult

# Next to this file, independent of the working directory
RUNS_DIR = Path(__file__).parent / "runs"
# Separate folder, so the batch results page never sees online runs
ONLINE_RUNS_DIR = Path(__file__).parent / "online_runs"

# Written last: a run without meta.json is incomplete and ignored
META_FILE = "meta.json"


def config_id(config: TrainConfig | OnlineConfig) -> str:
    # Short hash: same config gives the same id
    text = json.dumps(asdict(config), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:6]


def save_run(result: RunResult, save_model: bool = False) -> str:
    subset = result.config.subset
    version = _next_version(subset)
    run_id = f"{result.started_at:%Y-%m-%d_%H-%M-%S}_{subset}_V{version}_{config_id(result.config)}"
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True)

    _write_json(run_dir / "config.json", asdict(result.config))

    for name, model in result.models.items():
        model_dir = run_dir / _folder_name(name)
        model_dir.mkdir()
        _write_json(model_dir / "metrics.json", {"model": name, "scores": model.scores})
        model.predictions.write_parquet(model_dir / "predictions.parquet")
        if save_model:
            joblib.dump(model.estimator, model_dir / "model.joblib")

    _write_json(run_dir / META_FILE, {
        "version": version,
        "config_id": config_id(result.config),
        "started_at": result.started_at.isoformat(timespec="seconds"),
        "duration_s": round(result.duration_s, 2),
        "features": result.features,
        "versions": {package: metadata.version(package) for package in ("pdmdata", "scikit-learn", "polars")},
    })
    return run_id


def delete_run(run_id: str) -> None:
    run_dir = RUNS_DIR / run_id
    # Remove meta.json first so a failed delete leaves an ignored run
    (run_dir / META_FILE).unlink()
    shutil.rmtree(run_dir)


def load_runs() -> pl.DataFrame:
    # One row per run x model x split, with config and scores as columns
    rows = []
    for run_dir in _run_dirs():
        meta = _read_json(run_dir / META_FILE)
        config = _read_json(run_dir / "config.json")
        for metrics_file in sorted(run_dir.glob("*/metrics.json")):
            metrics = _read_json(metrics_file)
            for split, scores in metrics["scores"].items():
                rows.append({
                    "run": run_name(config["subset"], meta["version"]),
                    "run_id": run_dir.name,
                    "config_id": meta["config_id"],
                    "started_at": meta["started_at"],
                    "model": metrics["model"],
                    "split": split,
                    **scores,
                    **config,
                })
    return pl.DataFrame(rows, infer_schema_length=None)


def load_config(run_id: str) -> TrainConfig:
    data = _read_json(RUNS_DIR / run_id / "config.json")
    # JSON has no tuples, convert lists back
    return TrainConfig(**{key: tuple(value) if isinstance(value, list) else value for key, value in data.items()})


def load_predictions(run_id: str, model: str) -> pl.DataFrame:
    return pl.read_parquet(RUNS_DIR / run_id / _folder_name(model) / "predictions.parquet")


def load_all_predictions(run_id: str) -> pl.DataFrame:
    # Predictions of all models in a run, with a 'model' column
    frames = []
    for metrics_file in sorted((RUNS_DIR / run_id).glob("*/metrics.json")):
        name = _read_json(metrics_file)["model"]
        frame = pl.read_parquet(metrics_file.parent / "predictions.parquet")
        frames.append(frame.with_columns(pl.lit(name).alias("model")))
    return pl.concat(frames)


def load_model(run_id: str, model: str):
    return joblib.load(RUNS_DIR / run_id / _folder_name(model) / "model.joblib")


def run_name(subset: str, version: int) -> str:
    return f"{subset} V{version}"


# ---------- Online runs ----------

def save_online_run(result: OnlineRunResult, save_model: bool = False) -> str:
    # Same layout as save_run, the stream metrics are in predictions.parquet
    subset = result.config.subset
    version = _next_version(subset, ONLINE_RUNS_DIR)
    run_id = f"{result.started_at:%Y-%m-%d_%H-%M-%S}_{subset}_V{version}_{config_id(result.config)}"
    run_dir = ONLINE_RUNS_DIR / run_id
    run_dir.mkdir(parents=True)

    _write_json(run_dir / "config.json", asdict(result.config))

    for name, model in result.models.items():
        model_dir = run_dir / _folder_name(name)
        model_dir.mkdir()
        _write_json(model_dir / "metrics.json", {"model": name, "scores": model.scores})
        model.predictions.write_parquet(model_dir / "predictions.parquet")
        if save_model:
            # One model per stream: with drift and without drift
            for stream_name, estimator in model.estimators.items():
                joblib.dump(estimator, model_dir / f"model_{stream_name}.joblib")

    _write_json(run_dir / META_FILE, {
        "version": version,
        "config_id": config_id(result.config),
        "started_at": result.started_at.isoformat(timespec="seconds"),
        "duration_s": round(result.duration_s, 2),
        "features": result.features,
        "drift_start": result.drift_start,
        "versions": {package: metadata.version(package) for package in ("pdmdata", "river", "polars")},
    })
    return run_id


def online_run_names() -> dict[str, str]:
    # run_id -> readable name, newest first
    names = {}
    for run_dir in _run_dirs(ONLINE_RUNS_DIR):
        meta = _read_json(run_dir / META_FILE)
        config = _read_json(run_dir / "config.json")
        drift = config["drift"]
        drift_text = "geen drift" if drift is None else f"{drift['kind'].lower()} naar {drift['intro_subset']}"
        names[run_dir.name] = f"{run_name(config['subset'], meta['version'])} · {drift_text} · {meta['started_at']}"
    return names


def load_online_run(run_id: str) -> OnlineRunResult:
    # Everything the online page needs, without the model files
    run_dir = ONLINE_RUNS_DIR / run_id
    meta = _read_json(run_dir / META_FILE)
    config = _online_config(_read_json(run_dir / "config.json"))

    models = {}
    for metrics_file in run_dir.glob("*/metrics.json"):
        metrics = _read_json(metrics_file)
        models[metrics["model"]] = OnlineModelResult(
            scores=metrics["scores"],
            predictions=pl.read_parquet(metrics_file.parent / "predictions.parquet"),
            estimators={},
        )

    return OnlineRunResult(
        config=config,
        features=tuple(meta["features"]),
        drift_start=meta["drift_start"],
        # Same model order as chosen in the form
        models={name: models[name] for name in config.models if name in models},
        started_at=datetime.fromisoformat(meta["started_at"]),
        duration_s=meta["duration_s"],
    )


def load_online_model(run_id: str, model: str, stream: str = "drift"):
    return joblib.load(ONLINE_RUNS_DIR / run_id / _folder_name(model) / f"model_{stream}.joblib")


def _online_config(data: dict) -> OnlineConfig:
    # JSON has no tuples or dataclasses, convert them back
    drift = data.pop("drift")
    values = {key: tuple(value) if isinstance(value, list) else value for key, value in data.items()}
    return OnlineConfig(**values, drift=DriftConfig(**drift) if drift is not None else None)


def _next_version(subset: str, root: Path = RUNS_DIR) -> int:
    # Highest version + 1, so numbers are never reused
    versions = [
        _read_json(run_dir / META_FILE)["version"]
        for run_dir in _run_dirs(root)
        if _read_json(run_dir / "config.json")["subset"] == subset
    ]
    return max(versions, default=0) + 1


def _run_dirs(root: Path = RUNS_DIR) -> list[Path]:
    # Complete runs only, newest first (folder name starts with timestamp)
    if not root.exists():
        return []
    return sorted((path.parent for path in root.glob(f"*/{META_FILE}")), reverse=True)


def _folder_name(model: str) -> str:
    return model.lower().replace(" ", "_")


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
