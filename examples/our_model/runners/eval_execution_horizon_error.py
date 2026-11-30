"""固定同一 ordinary Dynamics 权重，比较不同状态提交间隔的递推误差。"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch

from examples.our_model.runners.eval_chunk_dynamics_comparison import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_CHECKPOINT_ROOT,
    DEFAULT_MAX_HORIZON,
    DEFAULT_MIN_START,
    DEFAULT_SAMPLING_SEED,
    DEFAULT_STARTS_PER_USER,
    evaluate_checkpoint,
    load_dynamics,
    plot_error_curves,
    summarize_curves,
    write_csv,
)
from examples.our_model.runners.eval_compounding_error import (
    DEFAULT_DATASET_PATH,
    DEFAULT_SEEDS,
    build_sampling_plan,
    load_trajectories,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_K = 5
"""执行间隔干预使用的 ordinary Dynamics 块长。"""

DEFAULT_EXECUTION_HORIZONS = (1, 3, 5)
"""同一个 K=5 Dynamics 上比较的前缀提交间隔。"""

DEFAULT_OUTPUT_DIR = Path("results_analysis/execution_horizon_error")
"""同权重状态提交间隔实验输出目录。"""


def build_parser() -> argparse.ArgumentParser:
    """构造固定 Dynamics 权重的执行间隔实验参数。

    Returns:
        argparse.ArgumentParser: 路径、窗口、模型块长与执行间隔的解析器。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--dataset-path", type=Path, default=Path(DEFAULT_DATASET_PATH))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-k", type=int, default=DEFAULT_MODEL_K)
    parser.add_argument(
        "--execution-horizons", type=int, nargs="+",
        default=list(DEFAULT_EXECUTION_HORIZONS),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--max-horizon", type=int, default=DEFAULT_MAX_HORIZON)
    parser.add_argument("--starts-per-user", type=int, default=DEFAULT_STARTS_PER_USER)
    parser.add_argument("--max-users", type=int)
    parser.add_argument("--min-start", type=int, default=DEFAULT_MIN_START)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES,
    )
    parser.add_argument("--sampling-seed", type=int, default=DEFAULT_SAMPLING_SEED)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=4)
    return parser


def validate_args(args: argparse.Namespace) -> tuple[int, ...]:
    """验证前缀配置并计算所有执行间隔的共同评估边界。

    Args:
        args (argparse.Namespace): 实验命令行参数。

    Returns:
        tuple[int, ...]: 不超过窗口长度的共同底层步数。

    Raises:
        ValueError: 当执行间隔、seed 或采样预算不合法时抛出。
    """

    if args.model_k <= 0 or args.max_horizon <= 0:
        raise ValueError("model-k and max-horizon must be positive.")
    if (
        not args.execution_horizons
        or len(set(args.execution_horizons)) != len(args.execution_horizons)
    ):
        raise ValueError("execution-horizons must be non-empty and unique.")
    if 1 not in args.execution_horizons or len(args.execution_horizons) < 2:
        raise ValueError("execution-horizons must include H=1 and a larger H.")
    if any(
        horizon <= 0 or horizon > args.model_k
        for horizon in args.execution_horizons
    ):
        raise ValueError("Every execution horizon must lie in [1, model-k].")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be non-empty and unique.")
    if any(getattr(args, field) <= 0 for field in (
        "starts_per_user", "batch_size", "bootstrap_samples", "torch_threads",
    )):
        raise ValueError("Sampling and compute budgets must be positive.")
    if args.max_users is not None and args.max_users <= 0:
        raise ValueError("max-users must be positive when provided.")
    if args.min_start < 0:
        raise ValueError("min-start must be non-negative.")
    boundary = math.lcm(*args.execution_horizons)
    horizons = tuple(range(boundary, args.max_horizon + 1, boundary))
    if not horizons:
        raise ValueError("max-horizon must reach a shared execution boundary.")
    return horizons


def main() -> None:
    """在同一组模型权重与固定真实动作下运行多种执行间隔对照。

    Returns:
        None；配对区间和实验元数据写入输出目录。

    Raises:
        ValueError: 当输入数据或 checkpoint 不满足可比性约束时抛出。
    """

    args = build_parser().parse_args()
    horizons = validate_args(args)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    )
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    trajectories = load_trajectories(args.dataset_path)
    sampling_plan = build_sampling_plan(
        trajectories=trajectories,
        max_horizon=args.max_horizon,
        starts_per_user=args.starts_per_user,
        min_start=args.min_start,
        sampling_seed=args.sampling_seed,
        max_users=args.max_users,
    )
    LOGGER.info(
        "固定窗口：users=%s windows=%s horizons=%s",
        len(sampling_plan.user_ids), len(sampling_plan.starts), horizons,
    )
    free_by_horizon: dict[int, list[np.ndarray]] = {
        execution_horizon: [] for execution_horizon in args.execution_horizons
    }
    teacher_by_horizon: dict[int, list[np.ndarray]] = {
        execution_horizon: [] for execution_horizon in args.execution_horizons
    }
    checkpoint_paths: dict[str, str] = {}
    expected_observation_spec: dict | None = None
    for seed in args.seeds:
        checkpoint_path = (
            args.checkpoint_root / f"K{args.model_k}" / "ordinary"
            / f"seed-{seed}" / "latest.pt"
        )
        dynamics, observation_spec = load_dynamics(
            checkpoint_path, args.model_k, device,
        )
        if expected_observation_spec is None:
            expected_observation_spec = observation_spec
        elif observation_spec != expected_observation_spec:
            raise ValueError("Observation specification differs across seeds.")
        checkpoint_paths[str(seed)] = str(checkpoint_path)
        for execution_horizon in args.execution_horizons:
            LOGGER.info(
                "评估同一 Dynamics：seed=%s K=%s H=%s",
                seed, args.model_k, execution_horizon,
            )
            free, teacher = evaluate_checkpoint(
                dynamics=dynamics,
                trajectories=trajectories,
                sampling_plan=sampling_plan,
                max_horizon=args.max_horizon,
                batch_size=args.batch_size,
                horizons=horizons,
                device=device,
                execution_horizon=execution_horizon,
            )
            free_by_horizon[execution_horizon].append(free)
            teacher_by_horizon[execution_horizon].append(teacher)
        del dynamics
    curves = {
        execution_horizon: (
            np.stack(free_by_horizon[execution_horizon]),
            np.stack(teacher_by_horizon[execution_horizon]),
        )
        for execution_horizon in args.execution_horizons
    }
    aggregate, paired = summarize_curves(
        curves, horizons, args.bootstrap_samples, args.bootstrap_seed,
    )
    for row in aggregate:
        row["execution_horizon"] = row.pop("chunk_size")
    for row in paired:
        row["execution_horizon"] = row.pop("chunk_size")
        row["reference_execution_horizon"] = row.pop("reference_chunk_size")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "aggregate_curves.csv", aggregate)
    write_csv(args.output_dir / "paired_vs_h1.csv", paired)
    plot_paths = plot_error_curves(
        args.output_dir,
        [{**row, "chunk_size": row["execution_horizon"]} for row in aggregate],
        series_name="H",
    )
    summary = {
        "status": "completed",
        "experiment": "same_dynamics_weights_execution_horizon_intervention",
        "interpretation": (
            "Model weights and logged actions are fixed while the state-update "
            "interval changes. Teacher-forcing errors measure prefix-specific "
            "fit; the free-minus-teacher gap measures recursive propagation. "
            "This offline diagnostic does not measure policy trajectory length."
        ),
        "data_scope": (
            "in_distribution_diagnostic; these checkpoints may have been "
            "pretrained on the same trajectory file"
        ),
        "model_k": args.model_k,
        "execution_horizons": args.execution_horizons,
        "evaluated_horizons": horizons,
        "max_horizon": args.max_horizon,
        "seeds": args.seeds,
        "num_users": len(sampling_plan.user_ids),
        "num_windows": len(sampling_plan.starts),
        "starts_per_user": args.starts_per_user,
        "sampling_seed": args.sampling_seed,
        "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_samples": args.bootstrap_samples,
        "uncertainty": "paired user bootstrap conditional on the fixed model seeds",
        "device": str(device),
        "observation_spec": expected_observation_spec,
        "checkpoint_paths": checkpoint_paths,
        "aggregate": aggregate,
        "paired_vs_h1": paired,
        "plot_paths": [str(path) for path in plot_paths],
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as file_obj:
        json.dump(summary, file_obj, ensure_ascii=False, indent=2)
    LOGGER.info("实验完成：%s", args.output_dir / "summary.json")


if __name__ == "__main__":
    main()
