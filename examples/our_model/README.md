# 自举 R/D 熵双头前缀策略

`multi_prefix_transformer` 现在只预测两个价值：回报 R、多样性熵 D。
没有长度 T 或规划成本 C 头，也不读取 MCD 主导类别表来构造训练奖励。
Actor、Dynamics 继续复用共享预训练资产；Q 从新初始化开始，不依赖旧 Adaptive Prefix 策略。
独立的 `runners/run_rave.py` 保持原有实现。

## 两种熵的区别与当前选择

| 信号 | 计算依据 | 含义 | 当前是否采用 |
|---|---|---|---|
| 项目已有的 DORL 熵 | `dataset.get_train_data()` 中的历史窗口与下一物品/类别条件频次，先建查表，再给推荐窗口打分 | 历史窗口对应的后续选择分布有多分散，是多样性的代理信号 | 是；直接复用 `rollout.entropy_rewards` |
| 当前推荐序列的类别熵 | 已推荐物品的类别占比 `p(c)`，计算 `-sum p(c) log p(c)` | 推荐序列本身的类别均衡程度 | 否；需要另定窗口、归一化与增量奖励 |

当前选择 DORL 熵是为了固定训练信号，检验额外预测长期熵价值的收益，避免同时改变奖励定义。
DORL 熵不是当前会话类别熵，也不等价于降低 MCD。它仍利用训练数据中的频次信息，
但不需要知道 MCD 中哪些类别属于主导类别。
查表缺失、历史不足时的默认值均沿用原 DORL 代码；本次没有另改这些规则。
现有 `get_entropy` 对仅一种后继的统计也返回 1，而通常的 Shannon 熵应为 0；
这是原项目的约定。若后续修正，应同时修正单头与双头，避免把奖励变化误认为新增 Q 头的收益。

## 双头训练目标

| 头 | 单步奖励 | 折扣 |
|---|---|---|
| R | 原 ACSAC/Adaptive Prefix 使用的完整 DORL shaped reward，包括已有熵项、不确定性项、平移/截断及动作惩罚 | 原 `gamma` |
| D | 同一步的原始 DORL 熵 `e_t`，不乘 `lambda_entropy`，不使用 MCD 或 `1−MCD` 增量 | 同一个 `gamma` |

因此 R 不是纯点击反馈头。保留 R 内已有的熵，保证单头与双头对照使用相同的回报定义。
双头的区别在于：R 评价总奖励，D 单独评价未来熵收益，在回报合格集合中单独发挥作用。
是否带来额外收益仍要通过实验验证，尤其在 R 已被熵项主导时，两头可能高度相关。

对执行了 `ell` 步的候选前缀，先按实际执行掩码构造：

```text
g_R = sum_{k=0}^{ell-1} gamma^k * r_{t+k}
g_D = sum_{k=0}^{ell-1} gamma^k * e_{t+k}
y_j = g_j + (1-done) * gamma^ell * Q_j^-(s_next, a_next), j in {R,D}
```

下一状态在 target Q 上使用同一选择规则确定**同一个**前缀 `a_next`，两头都从它续接，
不各自取最大值。所选 H 保留 TD(lambda)，所有合法 H 保留一步辅助 TD。
自然退出或到达 `max_turn` 时，两头续接均为零；导致退出的最后一次实际展示仍计入奖励。
R/D 的 TD 误差使用单位尺度，两个头的损失求和；R 项的数值尺度与单头 MSE 一致。
不再通过 reward 采样或 MCD 类别统计估计训练尺度。

## 前缀选择

对全部合法 `(candidate,H)`：

1. 计算 `R_max`，保留 `Q_R >= R_max - alpha_R * abs(R_max)`。
2. 在上述集合中选择 `Q_D` 最大者；同分时稳定取第一个。

默认 `alpha_R=0.01`，即最佳回报 Q 绝对值的 1%。合法性仍由剩余预算约束，
用户退出机制和默认 `max_turn=100` 保持原样。**不再设置长度门槛，也不保证实际会话长度不下降。**
D 使用折扣累计熵而非不折扣总和，避免把最终会话长度线性地累计进目标，
但长会话仍可能获得更多熵收益；这不是消除了所有长度偏好。

保留 `weighted` 作为可选双头加权消融：`R/s_R + eta_d*D/s_D`。
默认容差模式不使用 `eta_d` 决策，它只影响加权消融和综合诊断分数。

## 运行与保存

```bash
bash script/run_kuai_qv_suite.sh \
  --stage qv --qv-type multi_prefix_transformer \
  --chunk-size 5 --prefix-selection lexicographic \
  --prefix-return-tolerance 0.01
```

增加 `--dry-run` 可预览命令；增加 `--serial` 可串行执行。
沿用现有 GPU、种子、数据划分及共享预训练目录设置。
新输出标签为 `multi_prefix_transformer_entropy_rd_filter_r0.01`，
加权消融标签为 `multi_prefix_transformer_entropy_rd_weighted_d${ETA_D}`，均不复用原 MCD 模型目录。
使用同样参数执行 `--stage eval` 可评估相应新目录。
Python 参数写作 `--prefix_selection`、`--prefix_return_tolerance`；
基础脚本环境变量为 `PREFIX_SELECTION`、`PREFIX_RETURN_TOLERANCE`。
长度容差、`eta_t` 和 `eta_c` 已从这条 Shell 实验路径移除。
公共 Python parser 为独立 RAVE 保留了 `eta_t/eta_c/top_rate/scale_samples`，双头训练不使用这些字段。
训练必须开启 DORL 熵、配置正历史窗口且提供非空训练熵查表，否则报错。

新 checkpoint 格式为 `model_based_multi_prefix_transformer_v4_entropy_rd`。
保存分量顺序、熵奖励定义、两个折扣率、固定尺度和实际回报容差；评估恢复训练时的熵设置。
旧 v1/v2/v3 四头 Q 不能加载为新双头，需重新训练；共享 BC/Dynamics 可以继续使用。

## 日志与实验判断

筛选诊断保留 `selection/legal_count`、`return_survivors`、`return_budget`、`return_gap`、
`diversity_choice_available`，不再有长度筛选诊断。各头日志为 `critic/q_mean/R` 和 `/D`。
实际执行长度、所选 H 和终止比例仍作为行为指标记录；它们不是长度 Q 头。
`critic/q_mean` 与 `rollout/trajectory_reward` 兼容字段仍为综合诊断分数，
比较回报时应查看 R 分量和原有完整会话评估回报。

MCD 及其分段、会话等权指标继续保留在评估侧，不进入 R/D 奖励或 TD 目标。
配置中的 `multi_prefix_reward_metadata` 记录奖励来源及 `uses_mcd_training_reward=false`。
建议与同样使用 DORL 熵奖励的 Adaptive Prefix 比较多个种子的完整会话回报、长度及 MCD；
另加“相同双头训练但只按 R 选前缀”的消融，才能进一步分离辅助表征学习与 D 参与决策的效果。
本次没有增加该单独消融开关，也没有运行完整训练或宣称 MCD 改善。

```bash
/data/yuzhengyang/miniconda3/envs/easyrl4rec/bin/python -m unittest \
  examples.our_model.tests.test_prefix_selection \
  examples.our_model.tests.test_multi_prefix_transformer_agent \
  examples.our_model.tests.test_acsac_transformer_agent \
  examples.our_model.tests.test_transformer_chunk_critic \
  examples.our_model.tests.test_rave \
  examples.our_model.tests.test_chunk_dynamics -v
```
