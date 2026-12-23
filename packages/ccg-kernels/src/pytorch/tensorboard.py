"""可选的 PyTorch TensorBoard 依赖。"""


def resolve_summary_writer():
    """延迟导入可选依赖，使未启用 TensorBoard 的路径不受影响。"""
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter
