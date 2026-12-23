"""FFLogs 转换共用的时间精度。"""


def round_time(value: float) -> float:
    """四舍五入到 4 位小数，统一时间精度。"""
    return round(float(value), 4)
