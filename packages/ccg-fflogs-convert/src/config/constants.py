"""FFLogs 转换模块级常量定义。"""

MOVE_DIST_THRESHOLD = 3.0

POTION_BUFF_ID = 1000049
POTION_SKILL_ID = 99999

DEFAULT_DOWNTIME_GAP_SECONDS = 6.0

# 停手端点的动作仍可命中，边界内缩量默认采用动作队列窗口。
DOWNTIME_BOUNDARY_MARGIN = 0.05

# 多目标标记：双目标事件超过该间隔未刷新则开始新的标记区间，
# 最后一次双目标事件后保留一个短暂窗口，覆盖动作生效时刻的回放误差。
MULTI_TARGET_OBSERVATION_TIMEOUT_SECONDS = 2.0
MULTI_TARGET_MARKER_GRACE_SECONDS = 1.5


def _round_time(value: float) -> float:
    """四舍五入到 4 位小数，统一时间精度。"""
    return round(float(value), 4)
