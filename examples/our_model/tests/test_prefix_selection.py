"""验证回报容差后按熵择优的边界及 Shell 参数穿透。"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.our_model.models.prefix_selection import (  # noqa: E402
    PrefixSelectionConfig,
    PrefixUtility,
    select_prefix_indices,
)


class PrefixSelectionTest(unittest.TestCase):
    """覆盖回报门槛、负值、预算屏蔽、稳定同分和非法输入。"""

    def setUp(self) -> None:
        """固定 CPU 线程并准备双头单位尺度。"""

        torch.set_num_threads(1)
        self.utility = PrefixUtility()

    def test_return_filter_then_entropy_maximum(self) -> None:
        """高熵低回报者不得越过容差门槛，合格者直接按 D 决策。"""

        values = torch.tensor([[[100., .2], [99., .8], [98., .7], [90., 1000.]]])
        indices, metrics = select_prefix_indices(
            values, torch.ones(1, 4, dtype=torch.bool),
            PrefixSelectionConfig(return_tolerance=.02), self.utility,
        )
        self.assertEqual(indices.tolist(), [1])
        self.assertEqual(metrics["return_survivors"].tolist(), [3.])
        self.assertEqual(metrics["return_budget"].tolist(), [2.])
        self.assertEqual(metrics["return_gap"].tolist(), [1.])
        self.assertNotIn("length_survivors", metrics)

    def test_negative_and_zero_return_use_absolute_best(self) -> None:
        """负回报容差不能反转方向；最佳值为零时门槛仍为零。"""

        for values, expected in (
            ([[-100., .1], [-101., .8], [-103., 100.]], 1),
            ([[0., .1], [0., .8], [-.01, 100.]], 1),
        ):
            indices, _ = select_prefix_indices(
                torch.tensor([values]), torch.ones(1, 3, dtype=torch.bool),
                PrefixSelectionConfig(return_tolerance=.02), self.utility,
            )
            self.assertEqual(indices.tolist(), [expected])

    def test_invalid_high_value_prefixes_are_masked_and_ties_are_stable(self) -> None:
        """超预算前缀即使 R/D 都最高也不得参与；同分稳定取首个。"""

        indices, metrics = select_prefix_indices(
            torch.tensor([[[10., 2.], [10., 2.], [1000., 1000.], [float("nan"), 0.]]]),
            torch.tensor([[True, True, False, False]]), PrefixSelectionConfig(), self.utility,
        )
        self.assertEqual(indices.tolist(), [0])
        self.assertEqual(metrics["legal_count"].tolist(), [2.])

    def test_weighted_ablation_uses_only_rd(self) -> None:
        """可选加权消融仅有 R/D，不遗留长度或成本维度。"""

        indices, _ = select_prefix_indices(
            torch.tensor([[[10., 0.], [0., 100.]]]), torch.ones(1, 2, dtype=torch.bool),
            PrefixSelectionConfig(mode="weighted"), PrefixUtility(weights=(1., 1.)),
        )
        self.assertEqual(indices.tolist(), [1])

    def test_invalid_configuration_and_values_raise(self) -> None:
        """拒绝非有限容差、旧四维输入、空合法集合及合法位置的 NaN。"""

        for ratio in (-.01, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                PrefixSelectionConfig(return_tolerance=ratio)
        for values, valid in (
            (torch.zeros(1, 2, 4), torch.ones(1, 2, dtype=torch.bool)),
            (torch.zeros(1, 2, 2), torch.zeros(1, 2, dtype=torch.bool)),
            (torch.tensor([[[float("nan"), 0.]]]), torch.ones(1, 1, dtype=torch.bool)),
        ):
            with self.assertRaises(ValueError):
                select_prefix_indices(values, valid, PrefixSelectionConfig(), self.utility)
        with self.assertRaises(ValueError):
            PrefixUtility(scales=(1., 1., 1., 1.))


class PrefixSelectionShellTest(unittest.TestCase):
    """验证训练/评估参数、双头目录隔离及过时长度参数的拒绝。"""

    def test_suite_uses_new_entropy_paths_and_has_no_length_or_cost_knobs(self) -> None:
        """五个种子的训练和评估均应进入熵双头目录，避免覆盖原 MCD 结果。"""

        with tempfile.TemporaryDirectory() as output:
            command = [
                "bash", "script/run_kuai_qv_suite.sh", "--stage", "qv",
                "--qv-type", "multi_prefix_transformer", "--gpus", "0",
                "--output-root", output, "--serial", "--dry-run",
                "--prefix-return-tolerance", "0.02",
            ]
            environment = dict(os.environ, SEEDS="2023 2024 2025 2026 2027")
            result = subprocess.run(command, cwd=PROJECT_ROOT, env=environment,
                                    check=True, capture_output=True, text=True)
            self.assertIn("PREFIX_RETURN_TOLERANCE=0.02", result.stdout)
            self.assertIn("multi_prefix_transformer_entropy_rd_filter_r0.02/seed-2023", result.stdout)
            self.assertIn("TRAIN_STAGES=eval", result.stdout)
            for removed in ("PREFIX_LENGTH_TOLERANCE", "ETA_T=", "ETA_C="):
                self.assertNotIn(removed, result.stdout)
            weighted = subprocess.run(command + ["--prefix-selection", "weighted"],
                                      cwd=PROJECT_ROOT, env=environment,
                                      check=True, capture_output=True, text=True)
            self.assertIn("multi_prefix_transformer_entropy_rd_weighted_d", weighted.stdout)
            for arguments in (["--prefix-return-tolerance", "nan"], ["--prefix-length-tolerance", "0.1"]):
                invalid = subprocess.run(command + arguments, cwd=PROJECT_ROOT, env=environment,
                                         capture_output=True, text=True)
                self.assertNotEqual(invalid.returncode, 0)


if __name__ == "__main__":
    unittest.main()
