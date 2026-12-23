"""根据导出配置生成、验收和发布 ONNX 部署包。"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from ccg_models_export.config import OnnxExportConfig

from .checkpoint import load_policy_contracts
from .documents import write_package_documents
from .environment import validate_export_environment
from .graph import export_and_stamp
from .publish import publish_directory
from .runtime import verify_runtime


def export_package(config: OnnxExportConfig) -> Path:
    """所有验收和文档生成完成后才替换已有部署目录。"""
    checkpoint_path = config.checkpoint_path.resolve()
    output_dir = config.output_dir.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    if output_dir.exists() and not config.overwrite:
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}.export-", dir=output_dir.parent) as temporary:
        package_dir = Path(temporary)
        onnx, ort, onnxscript = validate_export_environment(
            precision=config.precision,
            ort_provider=config.ort_provider,
            validation_devices=config.validation_devices,
        )
        contracts = load_policy_contracts(
            checkpoint_path=checkpoint_path,
            deployment_profile_path=config.deployment_profile_path,
            precision=config.precision,
        )
        artifacts = export_and_stamp(
            onnx=onnx,
            contracts=contracts,
            package_dir=package_dir,
            opset=config.opset,
            precision=config.precision,
        )
        validation = verify_runtime(
            ort=ort,
            contracts=contracts,
            artifacts=artifacts,
            ort_provider=config.ort_provider,
            validation_devices=config.validation_devices,
        )
        write_package_documents(
            checkpoint_path=checkpoint_path,
            package_dir=package_dir,
            opset=config.opset,
            precision=config.precision,
            ort_provider=config.ort_provider,
            onnx=onnx,
            ort=ort,
            onnxscript=onnxscript,
            contracts=contracts,
            artifacts=artifacts,
            validation=validation,
        )
        publish_directory(package_dir, output_dir, overwrite=config.overwrite)
    return output_dir
