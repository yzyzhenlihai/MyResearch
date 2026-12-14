"""验证 R/D 熵双头的奖励、共同续接、边界、更新及 checkpoint。"""

from __future__ import annotations

import pickle
import sys
import tempfile
import types
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[3]
for relative_path in [".", "src", "src/tianshou"]:
    resolved_path = str(PROJECT_ROOT / relative_path)
    if resolved_path not in sys.path:
        sys.path.insert(0, resolved_path)

from examples.our_model.models.leave_model import RuleBasedLeaveModel  # noqa: E402
from examples.our_model.models.dorl_reward import DORLRewardModel  # noqa: E402
from examples.our_model.models.mac_agent import RolloutHistoryState  # noqa: E402
from examples.our_model.models.multi_prefix_agent import (  # noqa: E402
    MULTI_PREFIX_CHECKPOINT_FORMAT,
    MultiPrefixTransformerAgent,
)
from examples.our_model.models.prefix_selection import (  # noqa: E402
    PrefixSelectionConfig,
    PrefixUtility,
)
from examples.our_model.policy.action_mapper import ActionMapper  # noqa: E402
from examples.our_model.runners.common import (  # noqa: E402
    apply_checkpoint_model_config,
    build_entropy_reward_assets,
)
from examples.our_model.runners.run_dorl_mac import (  # noqa: E402
    build_common_argv,
    build_parser as build_smoke_parser,
)
from examples.our_model.runners.train_dorl_mac_qv import (  # noqa: E402
    build_multi_prefix_assets,
    build_parser as build_training_parser,
)
from examples.our_model.tests.test_chunk_dynamics import build_fixture  # noqa: E402
from examples.our_model.tests.test_mac_agent_unique_sampling import (  # noqa: E402
    attach_rollout_dependencies,
)

TEST_MAX_TURN = 9
TEST_GAMMA = 0.9


class EntropyRewardModel:
    """提供确定性熵及与 DORL 同形式 R 的测试奖励，避免使用类别热度。"""

    use_entropy_reward = True
    entropy_window = (1,)
    entropy_map = {(0,): 0.2, (1,): 0.6, (2,): 0.9, (3,): 0.3}

    def reward_components(
        self, raw_user_ids: torch.Tensor, item_ids: torch.Tensor,
        history_item_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """按 item 返回固定熵以及 1+5*熵的 shaped R，输入遵循 reward 接口。"""

        del raw_user_ids, history_item_ids
        entropy = torch.tensor([0.2, 0.6, 0.9, 0.3], device=item_ids.device)[item_ids]
        predictions = torch.ones_like(entropy)
        return {
            "reward": predictions + 5.0 * entropy,
            "pred_reward": predictions,
            "entropy": entropy,
            "uncertainty": torch.zeros_like(entropy),
        }


def build_multi_agent(selection_mode: str = "lexicographic") -> MultiPrefixTransformerAgent:
    """构造 K=3 的 CPU 双头 agent；参数为双头选择模式，返回完整测试依赖。"""

    mapper = ActionMapper(torch.eye(4), torch.device("cpu"))
    agent = MultiPrefixTransformerAgent(
        state_dim=2, action_dim=4, chunk_size=3,
        actor_hidden_dims=(8,), value_hidden_dims=(8,), gamma=TEST_GAMMA,
        device=torch.device("cpu"), action_mapper=mapper,
        critic_transformer_hidden_dim=16, critic_transformer_layers=1,
        critic_transformer_heads=4, critic_transformer_dropout=0.0,
        prefix_selection=PrefixSelectionConfig(mode=selection_mode),
    )
    attach_rollout_dependencies(agent, max_turn=TEST_MAX_TURN)
    agent.reward_model = EntropyRewardModel()
    agent.invalid_action_penalty = 0.0
    agent.observation_spec = {
        "representation": "precomputed_avg_observation_v1", "state_dim": 2,
    }
    return agent


class FixedMultiCritic(nn.Module):
    """按 batch 顺序返回固定 R/D 前缀价值，用于共同动作选择验证。"""

    def __init__(self, values: torch.Tensor) -> None:
        """保存形状 (B,K,2) 的测试价值。"""

        super().__init__()
        self.register_buffer("values", values)

    def forward(self, states: torch.Tensor, chunks: torch.Tensor) -> torch.Tensor:
        """忽略 states/chunks 的内容并返回初始化时的价值张量。"""

        del states, chunks
        return self.values


class ConstantMultiCritic(nn.Module):
    """为任意 batch 返回同一组双头续接价值。"""

    def __init__(self, chunk_size: int, values: tuple[float, float] = (10., 20.)) -> None:
        """保存前缀数 chunk_size 和 R/D 两个值。"""

        super().__init__()
        self.chunk_size = chunk_size
        self.register_buffer("values", torch.tensor(values))

    def forward(self, states: torch.Tensor, chunks: torch.Tensor) -> torch.Tensor:
        """按 states 的 batch 大小返回 (B,K,2)，chunks 仅用于接口兼容。"""

        del chunks
        return self.values.expand(states.shape[0], self.chunk_size, -1)


class ZeroMultiCritic(ConstantMultiCritic):
    """提供双头零 bootstrap，用于隔离块内奖励。"""

    def __init__(self, chunk_size: int) -> None:
        """指定前缀数并将两个价值都置零。"""

        super().__init__(chunk_size, (0., 0.))


class MultiPrefixTransformerAgentTest(unittest.TestCase):
    """覆盖物理双头输出、熵奖励 TD 数值和训练/评估的一致性。"""

    def setUp(self) -> None:
        """固定随机性并建立空历史的单样本 batch。"""

        torch.manual_seed(47)
        torch.set_num_threads(1)
        self.agent = build_multi_agent()
        self.batch = {
            "observations": torch.zeros(1, 2),
            "leave_history_item_ids": torch.full((1, TEST_MAX_TURN), -1, dtype=torch.long),
            "recommended_mask": torch.zeros(1, 4, dtype=torch.bool),
            "env_step": torch.zeros(1, dtype=torch.long),
            "initial_terminals": torch.zeros(1, dtype=torch.bool),
            "user_id": torch.zeros(1, dtype=torch.long),
        }

    def _prefix_target(self) -> object:
        """对固定候选 [0,1,2] 的三个合法 H 构造真实 rollout 单步 TD 目标。"""

        return self.agent._all_prefix_one_step_target(
            self.batch, types.SimpleNamespace(selected_item_ids=torch.tensor([[0, 1, 2]])),
            num_samples=2, repeat_policy="truncate", leave_policy="terminate",
        )

    def test_network_contains_only_two_outputs_and_no_popularity_buffer(self) -> None:
        """移除 T/C 必须改变实际网络维度，并去掉主导类别命中表。"""

        values = self.agent.critic(torch.zeros(2, 2), torch.zeros(2, 12))
        self.assertEqual(tuple(values.shape), (2, 3, 2))
        self.assertEqual(self.agent.critic.output[-1].out_features, 2)
        self.assertFalse(hasattr(self.agent, "dominant_hits"))
        self.assertEqual(self.agent.component_gammas, (TEST_GAMMA, TEST_GAMMA))

    def test_chunk_reward_uses_raw_entropy_and_masks_unexecuted_padding(self) -> None:
        """D 不乘 R 中的熵系数；未执行的 NaN 与大值不得进入标签。"""

        rollout = types.SimpleNamespace(
            step_rewards=torch.tensor([[2., 4., float("nan")]]),
            entropy_rewards=torch.tensor([[.2, .6, 1000.]]),
            chunk_valid=torch.tensor([[True, True, False]]),
        )
        torch.testing.assert_close(
            self.agent._component_chunk_rewards(rollout), torch.tensor([[5.6, .74]]),
        )
        rollout.entropy_rewards[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.agent._component_chunk_rewards(rollout)

    def test_target_bootstrap_and_deployment_choose_the_same_complete_vector(self) -> None:
        """R 最优动作与 D 最优动作不同时，两头仍须共享回报合格的同一前缀。"""

        agent = self.agent
        candidate_ids = torch.tensor([[[0, 1, 2]], [[3, 2, 1]]])
        candidate_chunks = agent._item_ids_to_chunk_vectors(candidate_ids)

        def fixed_candidates(*args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
            """忽略采样输入，返回固定的两个完整候选。"""

            return candidate_ids, candidate_chunks

        agent.sample_candidate_chunks = fixed_candidates
        values = torch.tensor([[[100., 0.], [10., 100.], [0., 1000.]],
                               [[99.5, 5.], [99., 20.], [80., 10000.]]])
        agent.critic = FixedMultiCritic(values)
        agent.target_critic = FixedMultiCritic(values)
        selected_ids, _, lengths = agent.select_adaptive_chunks(torch.zeros(1, 2), 2)
        self.assertEqual(selected_ids.tolist(), [[3, 2, 1]])
        self.assertEqual(lengths.tolist(), [2])
        history = RolloutHistoryState(
            states=torch.zeros(1, 2), leave_history=self.batch["leave_history_item_ids"],
            recommended_mask=self.batch["recommended_mask"],
            env_step=self.batch["env_step"], terminated=torch.tensor([False]),
        )
        torch.testing.assert_close(
            agent._target_state_values(history, 2, "truncate"), torch.tensor([[99., 20.]]),
        )
        history.terminated[:] = True
        torch.testing.assert_close(
            agent._target_state_values(history, 2, "truncate"), torch.zeros(1, 2),
        )
        _, _, lengths = agent.select_adaptive_chunks(
            torch.zeros(1, 2), 2, execution_budgets=torch.tensor([1]),
        )
        self.assertEqual(lengths.tolist(), [1])

    def test_all_prefix_targets_use_entropy_and_actual_duration_discount(self) -> None:
        """每个 H 的熵回报与续接均按实际环境步 gamma 折扣。"""

        self.agent.target_critic = ConstantMultiCritic(3)
        target = self._prefix_target()
        expected_rewards = torch.tensor([[[2., .2], [5.6, .74], [10.055, 1.469]]])
        torch.testing.assert_close(target.rewards, expected_rewards)
        expected = expected_rewards + torch.tensor([.9, .81, .729]).view(1, 3, 1) * torch.tensor([10., 20.])
        torch.testing.assert_close(target.values, expected)
        self.assertFalse(target.values.requires_grad)
        self.assertTrue(bool(target.valid.all()))

    def test_r_label_exactly_matches_original_acsac_rollout(self) -> None:
        """双头 R 的块内标签必须等于未改动的 ACSAC rollout 原有 reward_chunks。"""

        for execution_length in (1, 2, 3):
            with self.subTest(execution_length=execution_length):
                history = self.agent._initial_history_state(self.batch)
                rollout, _ = self.agent._rollout_one_chunk(
                    torch.tensor([[0, 1, 2]]), history,
                    repeat_policy="truncate", leave_policy="terminate",
                    execution_lengths=torch.tensor([execution_length]),
                )
                components = self.agent._component_chunk_rewards(rollout)
                torch.testing.assert_close(components[:, 0], rollout.reward_chunks)

    def test_real_dorl_reward_supplies_same_entropy_to_rd_without_rescaling(self) -> None:
        """真实 DORL 查表熵同时进入不变的 shaped R 和独立 D，不引入 MCD。"""

        with tempfile.TemporaryDirectory() as directory:
            predicted_path = Path(directory) / "predicted.pkl"
            with predicted_path.open("wb") as handle:
                pickle.dump([[1., 1., 1., 1.]], handle)
            self.agent.reward_model = DORLRewardModel(
                predicted_mat_path=str(predicted_path), raw_user_to_index={0: 0},
                device=torch.device("cpu"), reward_shift=False,
                entropy_map=EntropyRewardModel.entropy_map, entropy_window=(1,),
                lambda_entropy=5., feature_level=False, use_uncertainty_penalty=False,
            )
            self.agent.target_critic = ZeroMultiCritic(3)
            target = self._prefix_target()
            torch.testing.assert_close(
                target.rewards, torch.tensor([[[2., .2], [5.6, .74], [10.055, 1.469]]]),
            )

    def test_natural_exit_includes_terminal_entropy_and_stops_bootstrap(self) -> None:
        """原退出机制在第二个同类物品退出；终止物品的 R/D 仍须计入。"""

        self.agent.leave_model = RuleBasedLeaveModel(
            list_feat_small=[[1], [1], [2], [3]], num_leave_compute=1,
            leave_threshold=0., max_turn=TEST_MAX_TURN,
        )
        self.agent.target_critic = ConstantMultiCritic(3)
        target = self._prefix_target()
        self.assertEqual(target.effective_steps.tolist(), [[1, 2, 2]])
        self.assertEqual(target.done.tolist(), [[False, True, True]])
        torch.testing.assert_close(target.values[0, 1:], torch.tensor([[5.6, .74], [5.6, .74]]))

    def test_max_turn_excludes_overbudget_prefixes_and_stops_bootstrap(self) -> None:
        """预算剩一步时只执行一步，后续两个前缀无效，两个头均停止续接。"""

        self.batch["env_step"][:] = TEST_MAX_TURN - 1
        self.agent.target_critic = ConstantMultiCritic(3)
        target = self._prefix_target()
        self.assertEqual(target.valid.tolist(), [[True, False, False]])
        torch.testing.assert_close(target.values[0, 0], torch.tensor([2., .2]))
        self.assertTrue(bool(target.done[0, 0]))

    def test_td_lambda_discounts_both_heads_and_respects_terminal(self) -> None:
        """两段宏动作按 gamma^实际步数续接，末段终止后不读取大 bootstrap。"""

        first = types.SimpleNamespace(
            component_rewards=torch.tensor([[2., .2]]),
            chunk_discount=self.agent._component_discounts(torch.tensor([2])),
            bootstrap_values=torch.zeros(1, 2),
            rollout=types.SimpleNamespace(done_chunks=torch.tensor([False])),
        )
        second = types.SimpleNamespace(
            component_rewards=torch.tensor([[4., .6]]),
            chunk_discount=self.agent._component_discounts(torch.tensor([1])),
            bootstrap_values=torch.full((1, 2), 1000.),
            rollout=types.SimpleNamespace(done_chunks=torch.tensor([True])),
        )
        target = self.agent._td_lambda_target(types.SimpleNamespace(steps=[first, second]), 1.)
        torch.testing.assert_close(target, torch.tensor([[5.24, .686]]))

    def test_update_logs_only_rd_heads_and_return_filter(self) -> None:
        """真实优化步骤应更新双头参数，保留候选筛选诊断并去掉长度预测日志。"""

        _, _, batch = build_fixture()
        before = [parameter.detach().clone() for parameter in self.agent.critic.parameters()]
        optimizer = torch.optim.Adam(self.agent.critic.parameters(), lr=1e-3)
        metrics = self.agent.qv_update(batch, optimizer, 2, rollout_depth=2)
        for name in ("critic/q_mean/R", "critic/q_mean/D", "selection/return_survivors"):
            self.assertIn(name, metrics)
            self.assertTrue(torch.isfinite(torch.tensor(metrics[name])))
        self.assertFalse(any("length_" in name or name.endswith(("/T", "/C")) for name in metrics))
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, self.agent.critic.parameters())))

    def test_assets_require_training_entropy_without_mcd_categories(self) -> None:
        """双头资产只依赖现有训练熵；禁用熵或空查表应报错，不能静默训练零 D。"""

        utility, metadata = build_multi_prefix_assets(Namespace(eta_d=None), self.agent.reward_model)
        self.assertEqual(utility.scales, (1., 1.))
        self.assertFalse(metadata["uses_mcd_training_reward"])
        self.assertEqual(metadata["components"], ["R", "D"])
        for reward in (
            types.SimpleNamespace(use_entropy_reward=False),
            types.SimpleNamespace(use_entropy_reward=True, entropy_window=(), entropy_map={(0,): 1.}),
            types.SimpleNamespace(use_entropy_reward=True, entropy_window=(1,), entropy_map={}),
        ):
            with self.assertRaises(ValueError):
                build_multi_prefix_assets(Namespace(eta_d=None), reward)

    def test_entropy_statistics_use_only_training_data_interface(self) -> None:
        """从合成训练日志构建熵表，不提供任何测试数据或主导类别接口。"""

        training_rows = pd.DataFrame({
            "user_id": [0, 0, 0, 0], "item_id": [0, 1, 0, 2],
            "timestamp": [0, 1, 2, 3],
        })
        dataset = Mock(spec=["get_train_data"])
        dataset.get_train_data.return_value = (training_rows, None, pd.DataFrame(), None)
        args = Namespace(use_entropy_reward=True, feature_level=False,
                         entropy_window=[1], is_sorted=True)
        entropy_map, _, _ = build_entropy_reward_assets(args, dataset)
        dataset.get_train_data.assert_called_once_with()
        self.assertAlmostEqual(entropy_map[(0,)], 1.)

    def test_smoke_arguments_reach_training_parser_without_removed_knobs(self) -> None:
        """完整公共参数应能进入训练 parser，不再转发 T/C 或长度容差。"""

        args = build_smoke_parser().parse_args([
            "--critic_backbone", "multi_prefix_transformer",
            "--max_trajectories", "1", "--max_chunks", "4",
        ])
        common = build_common_argv(args)
        resolved = build_training_parser().parse_args(common + ["--bc_actor_ckpt", "unused.pt"])
        self.assertEqual(resolved.critic_backbone, "multi_prefix_transformer")
        self.assertFalse(hasattr(resolved, "prefix_length_tolerance"))
        for removed in ("--eta_t", "--eta_c", "--top_rate", "--prefix_length_tolerance"):
            self.assertNotIn(removed, common)

    def test_checkpoint_preserves_reward_policy_and_rejects_old_semantics(self) -> None:
        """保存明确的双头熵定义，旧四头和篡改奖励定义不得被静默加载。"""

        checkpoint = self.agent.checkpoint_state({})
        self.assertEqual(checkpoint["format"], MULTI_PREFIX_CHECKPOINT_FORMAT)
        self.assertEqual(checkpoint["components"], ("R", "D"))
        self.assertNotIn("dominant_hits", checkpoint)
        self.assertNotIn("prefix_length_tolerance", checkpoint["config"])
        restored = build_multi_agent("weighted")
        restored.load_checkpoint_state(checkpoint)
        self.assertEqual(restored.prefix_selection, self.agent.prefix_selection)
        for version in ("v1", "v2", "v3"):
            with self.assertRaisesRegex(ValueError, "retrain"):
                restored.load_checkpoint_state(dict(checkpoint, format=f"model_based_multi_prefix_transformer_{version}"))
        for key, value in (("components", ("R", "T")), ("diversity_reward_definition", "mcd"), ("component_gammas", (.9, 1.))):
            with self.assertRaises(ValueError):
                restored.load_checkpoint_state(dict(checkpoint, **{key: value}))

    def test_evaluation_uses_checkpoint_policy_and_entropy_configuration(self) -> None:
        """评估需恢复训练时容差、gamma 及熵设置，不读取长度参数。"""

        checkpoint = self.agent.checkpoint_state({
            "chunk_size": 3, "window_size": 2, "gamma": .9,
            "actor_hidden_dims": [8], "value_hidden_dims": [8],
            "dynamics_hidden_dims": [8], "state_representation": "test", "state_dim": 2,
            "critic_backbone": "multi_prefix_transformer", "use_entropy_reward": True,
            "entropy_window": [1, 2], "lambda_entropy": 5.,
        })
        args = Namespace(prefix_selection="weighted", prefix_return_tolerance=.8, use_entropy_reward=False)
        apply_checkpoint_model_config(args, checkpoint)
        self.assertEqual(args.prefix_selection, "lexicographic")
        self.assertEqual(args.prefix_return_tolerance, .01)
        self.assertEqual(args.entropy_window, [1, 2])
        self.assertTrue(args.use_entropy_reward)
        self.assertFalse(hasattr(args, "prefix_length_tolerance"))


if __name__ == "__main__":
    unittest.main()
