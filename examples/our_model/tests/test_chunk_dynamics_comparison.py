"""验证公共块边界上的自由递推和配对差值。"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from examples.our_model.runners.eval_chunk_dynamics_comparison import (
    evaluate_chunk_batch,
    summarize_curves,
)


class AdditiveChunkDynamics:
    """每个直接块预测加入固定偏差的确定性测试模型。

    Attributes:
        state_dim (int): 一维状态。
        action_dim (int): 一维占位动作。
        chunk_size (int): 一个预测跨越的底层步数。
        bias (float): 每块注入的状态误差。
    """

    def __init__(self, chunk_size: int, bias: float) -> None:
        """初始化具有已知累积误差的直接块模型。

        Args:
            chunk_size (int): 每次预测执行的正整数步数。
            bias (float): 每块额外加入的偏差。

        Raises:
            ValueError: 当块长非正时抛出。
        """

        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        self.chunk_size = chunk_size
        self.bias = bias
        self.state_dim = 1
        self.action_dim = 1

    def __call__(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """返回真实的块长增量加固定偏差。

        Args:
            states (torch.Tensor): `(B,1)` 起点状态。
            actions (torch.Tensor): `(B,K,1)` 占位动作。
            valid (torch.Tensor): `(B,K)` 有效位。

        Returns:
            torch.Tensor: `(B,1)` 下一个块边界的状态。
        """

        if actions.shape[1] != self.chunk_size:
            raise ValueError("Expected a padded chunk of model width.")
        return states + valid.sum(dim=1, keepdim=True) + self.bias


class ChunkDynamicsComparisonTest(unittest.TestCase):
    """检验公共边界误差不会混淆块长与预测时域。"""

    def test_chunk_recursion_has_one_bias_per_chunk(self) -> None:
        """自由误差逐块累积，教师误差始终等于一次偏差。"""

        teacher_states = torch.arange(6, dtype=torch.float32).reshape(1, 6, 1)
        targets = teacher_states + 1
        actions = torch.zeros((1, 6, 1))
        free, teacher = evaluate_chunk_batch(
            dynamics=AdditiveChunkDynamics(chunk_size=2, bias=0.1),
            teacher_states=teacher_states,
            actions=actions,
            targets=targets,
            horizons=(2, 4, 6),
        )
        np.testing.assert_allclose(free[0], [0.1, 0.2, 0.3], atol=1.0e-6)
        np.testing.assert_allclose(teacher[0], [0.1, 0.1, 0.1], atol=1.0e-6)

    def test_paired_delta_uses_same_users(self) -> None:
        """配对统计保留相同用户上的固定 K 差值。"""

        reference_free = np.array([[[1.0], [3.0]]], dtype=np.float32)
        reference_teacher = np.zeros_like(reference_free)
        chunk_free = reference_free - 0.5
        chunk_teacher = reference_teacher + 0.1
        _, deltas = summarize_curves(
            curves={
                1: (reference_free, reference_teacher),
                2: (chunk_free, chunk_teacher),
            },
            horizons=(2,),
            bootstrap_samples=20,
            bootstrap_seed=7,
        )
        free_delta = next(row for row in deltas if row["metric"] == "free_rmse")
        self.assertAlmostEqual(free_delta["mean_delta"], -0.5)
        self.assertAlmostEqual(free_delta["ci_low"], -0.5)
        self.assertAlmostEqual(free_delta["ci_high"], -0.5)

    def test_same_model_can_change_execution_horizon(self) -> None:
        """同一 K=5 模型在 H=1 与 H=5 时改变误差注入次数。"""

        teacher_states = torch.arange(15, dtype=torch.float32).reshape(1, 15, 1)
        targets = teacher_states + 1
        actions = torch.zeros((1, 15, 1))
        dynamics = AdditiveChunkDynamics(chunk_size=5, bias=0.1)
        free_h1, _ = evaluate_chunk_batch(
            dynamics, teacher_states, actions, targets,
            horizons=(5, 10, 15), execution_horizon=1,
        )
        free_h5, _ = evaluate_chunk_batch(
            dynamics, teacher_states, actions, targets,
            horizons=(5, 10, 15), execution_horizon=5,
        )
        np.testing.assert_allclose(free_h1[0], [0.5, 1.0, 1.5], atol=3.0e-6)
        np.testing.assert_allclose(free_h5[0], [0.1, 0.2, 0.3], atol=3.0e-6)


if __name__ == "__main__":
    unittest.main()
