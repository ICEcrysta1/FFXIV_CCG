"""优化器超参数边界测试。"""

import pytest
from ccg_contracts.optimizer import OptimizerConfig


@pytest.mark.parametrize("momentum", [0, 0.999])
@pytest.mark.parametrize("ns_steps", [1, 99])
def test_bc_optimizer_accepts_boundary_values(momentum, ns_steps):
    config = OptimizerConfig(name="muon", momentum=momentum, ns_steps=ns_steps)
    assert config.momentum == momentum
    assert config.ns_steps == ns_steps
