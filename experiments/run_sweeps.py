"""Experimental sweep runner for E1-E6 (MNIST DP-FedAvg across 5 seeds)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch

# Ensure project root is importable when invoked as `python experiments/run_sweeps.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fl.data import load_dataset
from fl.server import FLConfig, run_simulation

DEFAULT_ALPHAS = [100.0, 1.0, 0.5, 0.1]
DEFAULT_NOISES = [0.4, 0.8, 1.2]
DEFAULT_FIXED_CS = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]

# Worker-local preloaded dataset cache
_WORKER_DATA = None


def _init_worker(data_dir: str) -> None:
    global _WORKER_DATA
    torch.set_num_threads(1)
    _WORKER_DATA = load_dataset("mnist", data_dir=data_dir)


def _run_single_config(cfg: FLConfig) -> Tuple[Dict[str, object], pd.DataFrame]:
    global _WORKER_DATA
    if _WORKER_DATA is None:
        _WORKER_DATA = load_dataset("mnist", data_dir=cfg.data_dir)
    train_ds, test_ds, num_classes = _WORKER_DATA

    run_id = (
        f"{cfg.method}_a{cfg.alpha}_c{cfg.clip_norm}_z{cfg.noise_multiplier}_s{cfg.seed}"
    )
    res = run_simulation(cfg, preloaded_data=(train_ds, test_ds, num_classes))

    hist = res.history.copy()
    hist["run_id"] = run_id
    hist["dataset"] = cfg.dataset
    hist["alpha"] = cfg.alpha
    hist["clip_norm"] = cfg.clip_norm
    hist["noise_multiplier"] = cfg.noise_multiplier
    hist["method"] = cfg.method
    hist["seed"] = cfg.seed

    srow: Dict[str, object] = {
        "run_id": run_id,
        "dataset": cfg.dataset,
        "model_type": cfg.model_type,
        "alpha": cfg.alpha,
        "clip_norm": cfg.clip_norm,
        "noise_multiplier": cfg.noise_multiplier,
        "method": cfg.method,
        "seed": cfg.seed,
        "num_clients": cfg.num_clients,
        "clients_per_round": cfg.clients_per_round,
        "local_epochs": cfg.local_epochs,
        "rounds": cfg.rounds,
        "final_test_acc": float(hist["test_acc"].iloc[-1]),
        "final_test_loss": float(hist["test_loss"].iloc[-1]),
        "best_test_acc": float(hist["test_acc"].max()),
        "mean_bias_norm": float(hist["bias_norm"].mean()),
        "mean_bias_rel": float(hist["bias_rel"].mean()),
        "mean_cosine_sim": float(hist["cosine_sim"].mean()),
        "mean_clip_rate": float(hist["clip_rate"].mean()),
        "final_epsilon": float(hist["epsilon"].iloc[-1]),
    }
    for c_i, acc in enumerate(res.final_per_class_acc):
        srow[f"acc_class_{c_i}"] = float(acc)
    for c_i in range(num_classes):
        srow[f"group_clip_{c_i}"] = res.group_clip_summary.get(c_i, float("nan"))
        srow[f"group_norm_{c_i}"] = res.group_norm_summary.get(c_i, float("nan"))
    return srow, hist


def build_sweep_configs(
    alphas: List[float],
    noises: List[float],
    fixed_cs: List[float],
    seeds: List[int],
    rounds: int,
    num_clients: int,
    clients_per_round: int,
    local_epochs: int,
    batch_size: int,
    client_lr: float,
    model_type: str,
    data_dir: str,
) -> List[FLConfig]:
    configs: List[FLConfig] = []
    for seed in seeds:
        for alpha in alphas:
            # Non-private baseline (E5 / upper bound)
            configs.append(
                FLConfig(
                    dataset="mnist",
                    model_type=model_type,
                    num_clients=num_clients,
                    clients_per_round=clients_per_round,
                    local_epochs=local_epochs,
                    batch_size=batch_size,
                    client_lr=client_lr,
                    alpha=alpha,
                    clip_norm=1.0,
                    noise_multiplier=0.0,
                    method="none",
                    rounds=rounds,
                    seed=seed,
                    data_dir=data_dir,
                    device="cpu",
                )
            )
            for z in noises:
                # E2: Sweep fixed C
                for c_val in fixed_cs:
                    configs.append(
                        FLConfig(
                            dataset="mnist",
                            model_type=model_type,
                            num_clients=num_clients,
                            clients_per_round=clients_per_round,
                            local_epochs=local_epochs,
                            batch_size=batch_size,
                            client_lr=client_lr,
                            alpha=alpha,
                            clip_norm=c_val,
                            noise_multiplier=z,
                            method="fixed",
                            rounds=rounds,
                            seed=seed,
                            data_dir=data_dir,
                            device="cpu",
                        )
                    )
                # E5/E6: Adaptive, Normalize-then-clip, Per-layer
                for method, init_c in [("adaptive", 1.0), ("normalize", 1.0), ("per_layer", 1.0)]:
                    configs.append(
                        FLConfig(
                            dataset="mnist",
                            model_type=model_type,
                            num_clients=num_clients,
                            clients_per_round=clients_per_round,
                            local_epochs=local_epochs,
                            batch_size=batch_size,
                            client_lr=client_lr,
                            alpha=alpha,
                            clip_norm=init_c,
                            noise_multiplier=z,
                            method=method,
                            rounds=rounds,
                            seed=seed,
                            adaptive_lr=0.25,
                            data_dir=data_dir,
                            device="cpu",
                        )
                    )
    return configs


def run_all_sweeps(
    out_dir: Path,
    seeds: List[int],
    rounds: int = 20,
    num_clients: int = 100,
    clients_per_round: int = 25,
    local_epochs: int = 2,
    batch_size: int = 128,
    client_lr: float = 0.1,
    model_type: str = "small_mlp",
    workers: int = 12,
    quick: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = str(ROOT_DIR / "data")
    # Ensure MNIST files exist before spawning workers
    load_dataset("mnist", data_dir=data_dir)

    alphas = DEFAULT_ALPHAS if not quick else [100.0, 1.0, 0.1]
    noises = DEFAULT_NOISES if not quick else [0.4, 0.8]
    fixed_cs = DEFAULT_FIXED_CS

    configs = build_sweep_configs(
        alphas=alphas,
        noises=noises,
        fixed_cs=fixed_cs,
        seeds=seeds,
        rounds=rounds,
        num_clients=num_clients,
        clients_per_round=clients_per_round,
        local_epochs=local_epochs,
        batch_size=batch_size,
        client_lr=client_lr,
        model_type=model_type,
        data_dir=data_dir,
    )

    total = len(configs)
    max_workers = max(1, min(workers, os.cpu_count() or 4, total))
    print(f"Running {total} MNIST ({model_type}) configurations across {max_workers} CPU workers...", flush=True)
    t0 = time.time()

    summary_rows: List[Dict[str, object]] = []
    history_frames: List[pd.DataFrame] = []

    if max_workers == 1:
        _init_worker(data_dir)
        for idx, cfg in enumerate(configs, start=1):
            srow, hist = _run_single_config(cfg)
            summary_rows.append(srow)
            history_frames.append(hist)
            if idx % 20 == 0 or idx == total:
                elapsed = time.time() - t0
                print(f"[{idx}/{total}] {srow['run_id']} -> acc={srow['final_test_acc']*100:.1f}%, elapsed={elapsed:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_worker,
            initargs=(data_dir,),
        ) as pool:
            futures = [pool.submit(_run_single_config, cfg) for cfg in configs]
            for idx, fut in enumerate(as_completed(futures), start=1):
                srow, hist = fut.result()
                summary_rows.append(srow)
                history_frames.append(hist)
                if idx % 25 == 0 or idx == total:
                    elapsed = time.time() - t0
                    rate = idx / max(elapsed, 1e-6)
                    eta = (total - idx) / max(rate, 1e-6)
                    print(
                        f"[{idx}/{total}] {srow['run_id']} -> acc={srow['final_test_acc']*100:.1f}%, "
                        f"elapsed={elapsed:.1f}s, eta={eta:.1f}s",
                        flush=True,
                    )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["method", "alpha", "noise_multiplier", "clip_norm", "seed"]
    ).reset_index(drop=True)
    history_df = pd.concat(history_frames, ignore_index=True).sort_values(
        ["method", "alpha", "noise_multiplier", "clip_norm", "seed", "round"]
    ).reset_index(drop=True)

    summary_df.to_parquet(out_dir / "sweeps_summary.parquet", index=False)
    history_df.to_parquet(out_dir / "sweeps_history.parquet", index=False)
    summary_df.to_csv(out_dir / "sweeps_summary.csv", index=False)
    print(f"Saved {len(summary_df)} runs to {out_dir} in {time.time() - t0:.1f}s.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DP-FedAvg clipping bias sweeps.")
    parser.add_argument("--seeds", type=int, default=5, help="Number of random seeds (0..N-1).")
    parser.add_argument("--rounds", type=int, default=20, help="Rounds per run.")
    parser.add_argument("--workers", type=int, default=12, help="Parallel CPU worker processes.")
    parser.add_argument("--model", type=str, default="small_mlp", choices=["small_mlp", "small_cnn"])
    parser.add_argument("--quick", action="store_true", help="Run a smaller subset for smoke testing.")
    args = parser.parse_args()

    run_all_sweeps(
        out_dir=ROOT_DIR / "results",
        seeds=list(range(args.seeds)),
        rounds=args.rounds,
        model_type=args.model,
        workers=args.workers,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
