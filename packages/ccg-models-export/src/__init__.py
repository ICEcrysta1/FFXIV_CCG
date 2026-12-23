"""ONNX 导出、部署契约与发布校验。"""

from .contracts.contract import TENSOR_INPUT_NAMES, CapacityContract
from .contracts.deployment_contract import DeploymentContract, DeploymentManifest
from .contracts.deployment_profile import DeploymentProfile
from .policy.policy import OnnxPolicy
from .release.release import record_successful_parity, verify_release

__all__ = [
    "TENSOR_INPUT_NAMES",
    "CapacityContract",
    "DeploymentContract",
    "DeploymentManifest",
    "DeploymentProfile",
    "OnnxPolicy",
    "record_successful_parity",
    "verify_release",
]
