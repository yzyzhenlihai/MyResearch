"""回报与 DORL 熵双头的共同前缀选择及固定损失尺度。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

SELECTION_WEIGHTED = "weighted"
SELECTION_LEXICOGRAPHIC = "lexicographic"
SUPPORTED_PREFIX_SELECTIONS = (SELECTION_WEIGHTED, SELECTION_LEXICOGRAPHIC)
DEFAULT_PREFIX_SELECTION = SELECTION_LEXICOGRAPHIC
DEFAULT_PREFIX_RETURN_TOLERANCE = 0.01
"""回报容差为合法集合最佳回报 Q 绝对值的 1%。"""

PREFIX_COMPONENTS = ("R", "D")
NUM_PREFIX_COMPONENTS = len(PREFIX_COMPONENTS)
RETURN_COMPONENT = 0
DIVERSITY_COMPONENT = 1
DEFAULT_MULTI_WEIGHTS = (1.0, 0.2)
DEFAULT_MULTI_SCALES = (1.0, 1.0)
"""单位尺度保持 R 的原始 TD 误差；权重仅供 weighted 消融与诊断使用。"""


@dataclass(frozen=True)
class PrefixUtility:
    """保存双头固定正尺度及诊断权重，不依赖类别热度或评估统计。

    Attributes:
        scales (tuple[float, ...]): R/D 的两个固定正尺度，用于 TD 损失。
        weights (tuple[float, ...]): 仅用于加权消融及诊断的两个有限权重。
    """

    scales: tuple[float, ...] = DEFAULT_MULTI_SCALES
    weights: tuple[float, ...] = DEFAULT_MULTI_WEIGHTS

    def __post_init__(self) -> None:
        """检查双头尺度和权重；数量错误或数值非法时抛出 ValueError。"""

        if (
            len(self.scales) != NUM_PREFIX_COMPONENTS
            or len(self.weights) != NUM_PREFIX_COMPONENTS
        ):
            raise ValueError("PrefixUtility requires two R/D scales and weights.")
        if any(not math.isfinite(value) or value <= 0 for value in self.scales):
            raise ValueError("Prefix scales must be finite and positive.")
        if any(not math.isfinite(value) for value in self.weights):
            raise ValueError("Prefix weights must be finite.")

    def scalarize(self, components: torch.Tensor) -> torch.Tensor:
        """合成双头诊断分数，返回去掉末维的张量。

        Args:
            components (torch.Tensor): 末维为 R/D 两个分量的浮点张量。

        Returns:
            torch.Tensor: 固定尺度和权重下的综合分数。

        Raises:
            ValueError: 输入缺少双头末维。
        """

        if components.ndim == 0 or components.shape[-1] != NUM_PREFIX_COMPONENTS:
            raise ValueError("components must end with two R/D values.")
        return (
            components / components.new_tensor(self.scales)
            * components.new_tensor(self.weights)
        ).sum(dim=-1)


@dataclass(frozen=True)
class PrefixSelectionConfig:
    """训练、部署及 TD 续接共用的双头选择配置。

    Attributes:
        mode (str): lexicographic 为回报筛选后熵择优；weighted 为双头加权消融。
        return_tolerance (float): 最佳回报绝对值的容差比例，范围 [0,1]。
    """

    mode: str = DEFAULT_PREFIX_SELECTION
    return_tolerance: float = DEFAULT_PREFIX_RETURN_TOLERANCE

    def __post_init__(self) -> None:
        """检查模式及回报比例；非法配置抛出 ValueError。"""

        if self.mode not in SUPPORTED_PREFIX_SELECTIONS:
            raise ValueError(f"Unsupported prefix selection: {self.mode}")
        if not math.isfinite(self.return_tolerance) or not 0 <= self.return_tolerance <= 1:
            raise ValueError("prefix_return_tolerance must be finite and in [0, 1].")


def select_prefix_indices(
    components: torch.Tensor,
    valid: torch.Tensor,
    config: PrefixSelectionConfig,
    utility: PrefixUtility,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """在回报合格集合中选择熵价值最大的共同前缀。

    Args:
        components (torch.Tensor): (B,N,2) 的 R/D 价值，N 展平候选与 H。
        valid (torch.Tensor): 同设备 (B,N) 布尔掩码，每行至少一个合法前缀。
        config (PrefixSelectionConfig): 回报容差和选择模式。
        utility (PrefixUtility): weighted 模式及诊断使用的固定尺度和权重。

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]: 每行唯一索引及脱离梯度的
            筛选诊断。完全同分时稳定选择第一个，不读取长度或成本预测。

    Raises:
        ValueError: 形状、设备、合法集合或合法候选的数值非法。

    Example:
        >>> values = torch.tensor([[[50., 0.], [49.8, 1.]]])
        >>> select_prefix_indices(values, torch.ones(1, 2, dtype=torch.bool),
        ...     PrefixSelectionConfig(), PrefixUtility())[0].tolist()
        [1]
    """

    if components.ndim != 3 or components.shape[-1] != NUM_PREFIX_COMPONENTS:
        raise ValueError("components must have shape (B,N,2).")
    if not components.is_floating_point():
        raise ValueError("components must use a floating point dtype.")
    if valid.shape != components.shape[:-1] or valid.dtype != torch.bool:
        raise ValueError("valid must be a boolean tensor with shape (B,N).")
    if valid.device != components.device:
        raise ValueError("valid and components must be on the same device.")
    if components.shape[1] == 0 or not bool(valid.any(dim=1).all()):
        raise ValueError("Each state must have at least one legal prefix.")
    if not bool((torch.isfinite(components).all(dim=-1) | ~valid).all()):
        raise ValueError("Legal prefix Q values must be finite.")

    returns = components[..., RETURN_COMPONENT]
    best_return = returns.masked_fill(~valid, -torch.inf).amax(dim=1)
    return_budget = config.return_tolerance * best_return.abs()
    return_mask = valid & (returns >= (best_return - return_budget).unsqueeze(1))
    if config.mode == SELECTION_WEIGHTED:
        scores = utility.scalarize(components).masked_fill(~valid, -torch.inf)
    else:
        scores = components[..., DIVERSITY_COMPONENT].masked_fill(~return_mask, -torch.inf)
    indices = scores.argmax(dim=1)
    row_indices = torch.arange(components.shape[0], device=components.device)
    metrics = {
        "legal_count": valid.sum(dim=1).float(),
        "return_survivors": return_mask.sum(dim=1).float(),
        "return_budget": return_budget,
        "return_gap": best_return - returns[row_indices, indices],
        "diversity_choice_available": (return_mask.sum(dim=1) > 1).float(),
    }
    return indices, {name: value.detach() for name, value in metrics.items()}
