"""在相同真实动作窗口比较 ordinary 不同 K 的状态递推误差。"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from itertools import cycle
from pathlib import Path

import numpy as np
import torch

from examples.our_model.models.chunk_dynamics import ChunkDynamics
from examples.our_model.runners.eval_compounding_error import (
    CHECKPOINT_FORMAT,
    DEFAULT_DATASET_PATH,
    DEFAULT_SEEDS,
    build_sampling_plan,
    iter_window_batches,
    load_trajectories,
)
from examples.our_model.runners.common import set_mpl_cache_to_tmp

LOGGER = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_ROOT = Path("saved_models/KuaiEnv-v0/QV_suite")
"""ordinary 不同块长的 checkpoint 根目录。"""

DEFAULT_OUTPUT_DIR = Path("results_analysis/chunk_dynamics_comparison")
"""共享动作窗口动力学对照的输出目录。"""

DEFAULT_CHUNK_SIZES = (1, 3, 5)
"""与 K=1 逐步递推进行配对比较的块长。"""

DEFAULT_MAX_HORIZON = 100
"""抽样窗口覆盖的底层交互步数。"""

DEFAULT_STARTS_PER_USER = 10
"""每位用户最多抽取的窗口数。"""

DEFAULT_BATCH_SIZE = 256
"""动力学推断的窗口 batch 大小。"""

DEFAULT_BOOTSTRAP_SAMPLES = 2000
"""用户级配对 bootstrap 重采样次数。"""

DEFAULT_SAMPLING_SEED = 2029
"""固定真实动作窗口抽样随机种子。"""

DEFAULT_BOOTSTRAP_SEED = 2030
"""用户级配对 bootstrap 随机种子。"""

DEFAULT_MIN_START = 3
"""跳过状态编码初始化过渡段的最小起点。"""

DEFAULT_CI_LEVEL = 0.95
"""均值和配对差值的双侧区间置信水平。"""


def build_parser() -> argparse.ArgumentParser:
    """构造普通模型块级动力学对照参数。

    Returns:
        argparse.ArgumentParser: 支持配置 checkpoint、窗口和计算预算的解析器。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--dataset-path", type=Path, default=Path(DEFAULT_DATASET_PATH))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--chunk-sizes", type=int, nargs="+", default=list(DEFAULT_CHUNK_SIZES),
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
    """校验实验配置并给出所有模型可同时预测的底层步数。

    Args:
        args (argparse.Namespace): 命令行实验参数。

    Returns:
        tuple[int, ...]: 所有 K 的公共 chunk 边界，例如 K=1/3/5 时为 15 的倍数。

    Raises:
        ValueError: 当参数非正、seed 重复或窗口无公共边界时抛出。
    """

    if not args.chunk_sizes or len(set(args.chunk_sizes)) != len(args.chunk_sizes):
        raise ValueError("chunk-sizes must be non-empty and unique.")
    if 1 not in args.chunk_sizes or len(args.chunk_sizes) < 2:
        raise ValueError("chunk-sizes must include K=1 and at least one larger K.")
    if any(chunk_size <= 0 for chunk_size in args.chunk_sizes):
        raise ValueError("chunk-sizes must be positive.")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be non-empty and unique.")
    positive_fields = (
        "max_horizon", "starts_per_user", "batch_size", "bootstrap_samples",
        "torch_threads",
    )
    if any(getattr(args, field) <= 0 for field in positive_fields):
        raise ValueError(f"{positive_fields} must all be positive.")
    if args.max_users is not None and args.max_users <= 0:
        raise ValueError("max-users must be positive when provided.")
    if args.min_start < 0:
        raise ValueError("min-start must be non-negative.")
    boundary = math.lcm(*args.chunk_sizes)
    horizons = tuple(range(boundary, args.max_horizon + 1, boundary))
    if not horizons:
        raise ValueError("max-horizon must reach a common chunk boundary.")
    return horizons


def evaluate_chunk_batch(
    dynamics: ChunkDynamics,
    teacher_states: torch.Tensor,
    actions: torch.Tensor,
    targets: torch.Tensor,
    horizons: tuple[int, ...],
    execution_horizon: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """在公共边界计算自由递推与真实起点单次预测的状态 RMSE。

    Args:
        dynamics (ChunkDynamics): 已加载权重的 K 步直接预测模型。
        teacher_states (torch.Tensor): 真实当前状态 `(B,H,D_s)`。
        actions (torch.Tensor): 固定真实动作 `(B,H,D_a)`。
        targets (torch.Tensor): 真实下一状态 `(B,H,D_s)`。
        horizons (tuple[int, ...]): 严格递增且可被 K 整除的公共预测步数。
        execution_horizon (int | None): 实际每次提交的前缀长度；为空时使用 K。

    Returns:
        tuple[np.ndarray, np.ndarray]: 自由递推与真实起点单次预测的
            `(B,len(horizons))` RMSE；两者使用完全相同的动作与目标。

    Raises:
        ValueError: 当张量形状或边界不满足模型契约时抛出。
        FloatingPointError: 当模型输出或误差非有限时抛出。

    Example:
        >>> model = ChunkDynamics(2, 1, 2, (8,))
        >>> states = torch.zeros(1, 4, 2)
        >>> actions = torch.zeros(1, 4, 1)
        >>> evaluate_chunk_batch(model, states, actions, states, (2, 4))[0].shape
        (1, 2)
    """

    if teacher_states.ndim != 3 or actions.ndim != 3 or targets.ndim != 3:
        raise ValueError("states, actions and targets must be three-dimensional.")
    if teacher_states.shape != targets.shape:
        raise ValueError("teacher_states and targets must share shape.")
    if teacher_states.shape[:2] != actions.shape[:2]:
        raise ValueError("state and action batch/horizon axes must match.")
    if teacher_states.shape[-1] != dynamics.state_dim:
        raise ValueError("state dimension does not match checkpoint.")
    if actions.shape[-1] != dynamics.action_dim:
        raise ValueError("action dimension does not match checkpoint.")
    step_size = dynamics.chunk_size if execution_horizon is None else execution_horizon
    if step_size <= 0 or step_size > dynamics.chunk_size:
        raise ValueError("execution_horizon must lie in [1, chunk_size].")
    if not horizons or any(horizon % step_size for horizon in horizons):
        raise ValueError("horizons must be non-empty chunk boundaries.")
    if tuple(sorted(set(horizons))) != horizons or horizons[-1] > actions.shape[1]:
        raise ValueError("horizons must be increasing and fit the window.")

    batch_size = len(teacher_states)
    free_errors = np.empty((batch_size, len(horizons)), dtype=np.float32)
    teacher_errors = np.empty_like(free_errors)
    free_state = teacher_states[:, 0]
    horizon_to_column = {horizon: column for column, horizon in enumerate(horizons)}
    valid = torch.ones(
        (batch_size, dynamics.chunk_size), device=actions.device, dtype=torch.bool,
    )
    if step_size < dynamics.chunk_size:
        valid[:, step_size:] = False
    with torch.no_grad():
        for start in range(0, horizons[-1], step_size):
            stop = start + step_size
            action_chunk = torch.zeros(
                (batch_size, dynamics.chunk_size, dynamics.action_dim),
                device=actions.device, dtype=actions.dtype,
            )
            action_chunk[:, :step_size] = actions[:, start:stop]
            # 教师输入是同一真实轨迹在块起点的状态；自由输入仅继承预测状态。
            teacher_prediction = dynamics(
                teacher_states[:, start], action_chunk, valid,
            )
            free_state = dynamics(free_state, action_chunk, valid)
            if stop not in horizon_to_column:
                continue
            if (
                not torch.isfinite(teacher_prediction).all()
                or not torch.isfinite(free_state).all()
            ):
                raise FloatingPointError(
                    f"Non-finite state prediction at horizon {stop}."
                )
            target_state = targets[:, stop - 1]
            column = horizon_to_column[stop]
            for predictions, errors in (
                (free_state, free_errors), (teacher_prediction, teacher_errors),
            ):
                rmse = torch.mean((predictions - target_state).square(), dim=-1).sqrt()
                if not torch.isfinite(rmse).all():
                    raise FloatingPointError(
                        f"Non-finite state RMSE at horizon {stop}."
                    )
                errors[:, column] = rmse.cpu().numpy()
    return free_errors, teacher_errors


def load_dynamics(
    checkpoint_path: Path,
    expected_chunk_size: int,
    device: torch.device,
) -> tuple[ChunkDynamics, dict]:
    """加载并校验一个 ordinary checkpoint 中的 Dynamics。

    Args:
        checkpoint_path (Path): 本地可信 checkpoint 路径。
        expected_chunk_size (int): 路径声明的块长。
        device (torch.device): 推断设备。

    Returns:
        tuple[ChunkDynamics, dict]: 冻结模型和 checkpoint 声明的状态编码契约。

    Raises:
        FileNotFoundError: 当 checkpoint 不存在时抛出。
        ValueError: 当格式、块长或模型尺寸不符时抛出。
    """

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Unexpected checkpoint format: {checkpoint_path}")
    config = payload.get("config", {})
    if int(config.get("chunk_size", -1)) != expected_chunk_size:
        raise ValueError(f"Checkpoint chunk_size mismatch: {checkpoint_path}")
    if payload.get("dynamics") is None:
        raise ValueError(f"Checkpoint has no dynamics: {checkpoint_path}")
    observation_spec = payload.get("observation_spec")
    if not isinstance(observation_spec, dict) or not observation_spec:
        raise ValueError(f"Checkpoint has no observation_spec: {checkpoint_path}")
    state_dim = int(config.get("state_dim", -1))
    action_dim = int(config.get("action_dim", -1))
    hidden_dims = tuple(int(value) for value in config.get("dynamics_hidden_dims", ()))
    if not hidden_dims or min(state_dim, action_dim, *hidden_dims) <= 0:
        raise ValueError(f"Invalid dynamics dimensions: {checkpoint_path}")
    dynamics = ChunkDynamics(
        state_dim=state_dim,
        action_dim=action_dim,
        chunk_size=expected_chunk_size,
        hidden_dims=hidden_dims,
    ).to(device)
    dynamics.load_state_dict(payload["dynamics"], strict=True)
    dynamics.eval()
    dynamics.requires_grad_(False)
    return dynamics, observation_spec


def evaluate_checkpoint(
    dynamics: ChunkDynamics,
    trajectories: list[dict],
    sampling_plan: object,
    max_horizon: int,
    batch_size: int,
    horizons: tuple[int, ...],
    device: torch.device,
    execution_horizon: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """把固定动作窗口误差先按用户平均，保持各用户等权。

    Args:
        dynamics (ChunkDynamics): 当前 seed 和块长的模型。
        trajectories (list[dict]): 预编码真实交互轨迹。
        sampling_plan (object): 全部模型复用的用户与窗口抽样计划。
        max_horizon (int): 原始抽样窗口长度。
        batch_size (int): 一次前向的窗口数。
        horizons (tuple[int, ...]): 公共 chunk 边界。
        device (torch.device): 模型设备。
        execution_horizon (int | None): 每次提交的有效前缀长度；为空时使用 K。

    Returns:
        tuple[np.ndarray, np.ndarray]: `(num_users,num_horizons)` 用户均值曲线。
    """

    num_users = len(sampling_plan.user_ids)
    free_sums = np.zeros((num_users, len(horizons)), dtype=np.float64)
    teacher_sums = np.zeros_like(free_sums)
    for user_indices, teacher_states, actions, targets in iter_window_batches(
        trajectories, sampling_plan, max_horizon, batch_size,
    ):
        free_errors, teacher_errors = evaluate_chunk_batch(
            dynamics=dynamics,
            teacher_states=torch.as_tensor(teacher_states, device=device),
            actions=torch.as_tensor(actions, device=device),
            targets=torch.as_tensor(targets, device=device),
            horizons=horizons,
            execution_horizon=execution_horizon,
        )
        np.add.at(free_sums, user_indices, free_errors)
        np.add.at(teacher_sums, user_indices, teacher_errors)
    counts = sampling_plan.starts_per_user[:, None]
    return (
        (free_sums / counts).astype(np.float32),
        (teacher_sums / counts).astype(np.float32),
    )


def summarize_curves(
    curves: dict[int, tuple[np.ndarray, np.ndarray]],
    horizons: tuple[int, ...],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[list[dict], list[dict]]:
    """用同一用户抽样产生每个 K 的区间和相对 K=1 的配对差值。

    Args:
        curves (dict[int, tuple[np.ndarray, np.ndarray]]): 每个 K 的
            `(seed,user,horizon)` 自由和教师 RMSE。
        horizons (tuple[int, ...]): 公共预测底层步数。
        bootstrap_samples (int): 重采样次数。
        bootstrap_seed (int): 确定性抽样种子。

    Returns:
        tuple[list[dict], list[dict]]: 逐 K 汇总和相对 K=1 的配对差值行。

    Raises:
        ValueError: 当缺少 K=1 或各 K 用户、seed 形状不一致时抛出。
    """

    if 1 not in curves:
        raise ValueError("K=1 is required as the stepwise reference.")
    user_curves = {
        chunk_size: (free.mean(axis=0), teacher.mean(axis=0))
        for chunk_size, (free, teacher) in curves.items()
    }
    reference_shape = user_curves[1][0].shape
    if any(
        value.shape != reference_shape
        for pair in user_curves.values()
        for value in pair
    ):
        raise ValueError("All curves must have the same user/horizon shape.")
    if reference_shape[1] != len(horizons):
        raise ValueError("Curve horizon axis does not match horizons.")
    rng = np.random.default_rng(bootstrap_seed)
    sampled_users = rng.integers(
        0, reference_shape[0], size=(bootstrap_samples, reference_shape[0]),
    )
    alpha = (1.0 - DEFAULT_CI_LEVEL) / 2.0
    quantiles = (100 * alpha, 100 * (1 - alpha))
    rows: list[dict] = []
    delta_rows: list[dict] = []
    for chunk_size, (free, teacher) in sorted(user_curves.items()):
        gap = free - teacher
        for horizon_index, horizon in enumerate(horizons):
            for metric_name, values in (
                ("free_rmse", free), ("teacher_rmse", teacher),
                ("compounding_gap_rmse", gap),
            ):
                user_values = values[:, horizon_index]
                bootstrap_means = user_values[sampled_users].mean(axis=1)
                low, high = np.percentile(bootstrap_means, quantiles)
                rows.append({
                    "chunk_size": chunk_size,
                    "horizon": horizon,
                    "metric": metric_name,
                    "mean": float(user_values.mean()),
                    "ci_low": float(low),
                    "ci_high": float(high),
                })
            if chunk_size == 1:
                continue
            for metric_name, values, reference in (
                ("free_rmse", free, user_curves[1][0]),
                ("compounding_gap_rmse", gap, user_curves[1][0] - user_curves[1][1]),
            ):
                user_delta = values[:, horizon_index] - reference[:, horizon_index]
                bootstrap_means = user_delta[sampled_users].mean(axis=1)
                low, high = np.percentile(bootstrap_means, quantiles)
                delta_rows.append({
                    "chunk_size": chunk_size,
                    "reference_chunk_size": 1,
                    "horizon": horizon,
                    "metric": metric_name,
                    "mean_delta": float(user_delta.mean()),
                    "ci_low": float(low),
                    "ci_high": float(high),
                })
    return rows, delta_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    """按字典字段顺序保存非空实验汇总表。

    Args:
        path (Path): CSV 输出路径。
        rows (list[dict]): 字段一致的非空记录。

    Returns:
        None.

    Raises:
        ValueError: 当没有可写记录时抛出。
    """

    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_error_curves(
    output_dir: Path, rows: list[dict], series_name: str = "K",
) -> list[Path]:
    """绘制同底层步数下各 K 的自由状态误差与传播增量。

    Args:
        output_dir (Path): PNG 与 PDF 输出目录。
        rows (list[dict]): `summarize_curves` 产生的逐 K 聚合记录。
        series_name (str): 图例中的系列变量名，默认模型块长 K。

    Returns:
        list[Path]: 已保存的图像路径。

    Raises:
        ValueError: 当记录为空时抛出。
    """

    if not rows:
        raise ValueError("No aggregate rows are available for plotting.")
    set_mpl_cache_to_tmp()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4), constrained_layout=True)
    colors = ("#2563EB", "#D97706", "#7C3AED", "#059669")
    chunk_sizes = sorted({int(row["chunk_size"]) for row in rows})
    for color, chunk_size in zip(cycle(colors), chunk_sizes):
        for axis, metric in zip(
            axes, ("free_rmse", "compounding_gap_rmse"),
        ):
            selected = sorted(
                (row for row in rows
                 if row["chunk_size"] == chunk_size and row["metric"] == metric),
                key=lambda row: row["horizon"],
            )
            horizons = [row["horizon"] for row in selected]
            axis.plot(
                horizons, [row["mean"] for row in selected],
                marker="o", color=color, label=f"{series_name}={chunk_size}",
            )
            axis.fill_between(
                horizons,
                [row["ci_low"] for row in selected],
                [row["ci_high"] for row in selected],
                color=color, alpha=0.15,
            )
    axes[0].set_ylabel("Free-running state RMSE")
    axes[1].set_ylabel("Free-running - teacher-forcing RMSE")
    axes[1].axhline(0.0, color="#64748B", linewidth=0.8)
    for axis in axes:
        axis.set_xlabel("Environment steps")
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    paths = [
        output_dir / "chunk_dynamics_error_curves.png",
        output_dir / "chunk_dynamics_error_curves.pdf",
    ]
    for path in paths:
        figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return paths


def main() -> None:
    """运行共享真实动作窗口的 K=1/3/5 Dynamics 误差对照。

    Returns:
        None；结果写入输出目录的 JSON 和 CSV。

    Raises:
        ValueError: 当配置、样本或 checkpoint 不满足可比性要求时抛出。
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
    curves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    checkpoint_paths: dict[str, str] = {}
    expected_dims: tuple[int, int] | None = None
    expected_observation_spec: dict | None = None
    for chunk_size in args.chunk_sizes:
        free_seeds: list[np.ndarray] = []
        teacher_seeds: list[np.ndarray] = []
        for seed in args.seeds:
            checkpoint_path = (
                args.checkpoint_root / f"K{chunk_size}" / "ordinary"
                / f"seed-{seed}" / "latest.pt"
            )
            dynamics, observation_spec = load_dynamics(
                checkpoint_path, chunk_size, device,
            )
            model_dims = (dynamics.state_dim, dynamics.action_dim)
            if expected_dims is None:
                expected_dims = model_dims
            elif model_dims != expected_dims:
                raise ValueError(
                    "Checkpoint state/action dimensions differ across K or seed."
                )
            if expected_observation_spec is None:
                expected_observation_spec = observation_spec
            elif observation_spec != expected_observation_spec:
                raise ValueError(
                    "Checkpoint observation_spec differs across K or seed."
                )
            checkpoint_paths[f"K{chunk_size}/seed-{seed}"] = str(checkpoint_path)
            LOGGER.info("评估 K=%s seed=%s", chunk_size, seed)
            free, teacher = evaluate_checkpoint(
                dynamics, trajectories, sampling_plan, args.max_horizon,
                args.batch_size, horizons, device,
            )
            free_seeds.append(free)
            teacher_seeds.append(teacher)
            del dynamics
        curves[chunk_size] = (np.stack(free_seeds), np.stack(teacher_seeds))
    rows, delta_rows = summarize_curves(
        curves, horizons, args.bootstrap_samples, args.bootstrap_seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "aggregate_curves.csv", rows)
    write_csv(args.output_dir / "paired_vs_k1.csv", delta_rows)
    plot_paths = plot_error_curves(args.output_dir, rows)
    summary = {
        "status": "completed",
        "experiment": "ordinary_fixed_logged_action_chunk_dynamics_comparison",
        "data_scope": (
            "in_distribution_diagnostic; these checkpoints may have been "
            "pretrained on the same trajectory file"
        ),
        "interpretation": (
            "Fixed logged actions isolate state-prediction propagation. "
            "Paired deltas compare models on identical windows; they do not "
            "identify causes of on-policy trajectory-length differences."
        ),
        "max_horizon": args.max_horizon,
        "evaluated_horizons": horizons,
        "chunk_sizes": args.chunk_sizes,
        "seeds": args.seeds,
        "num_users": len(sampling_plan.user_ids),
        "num_windows": len(sampling_plan.starts),
        "starts_per_user": args.starts_per_user,
        "sampling_seed": args.sampling_seed,
        "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_samples": args.bootstrap_samples,
        "uncertainty": "paired user bootstrap conditional on the fixed model seeds",
        "device": str(device),
        "checkpoint_paths": checkpoint_paths,
        "observation_spec": expected_observation_spec,
        "aggregate": rows,
        "paired_vs_k1": delta_rows,
        "plot_paths": [str(path) for path in plot_paths],
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as file_obj:
        json.dump(summary, file_obj, ensure_ascii=False, indent=2)
    LOGGER.info("实验完成：%s", args.output_dir / "summary.json")


if __name__ == "__main__":
    main()
