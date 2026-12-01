"""squadpool 核心 API（初始未实现，仅标准库）。"""


class SquadPool:
    def __init__(self, cap):
        """构造"""
        raise NotImplementedError

    def alloc(self):
        """分配"""
        raise NotImplementedError

    def free(self, idx):
        """回收"""
        raise NotImplementedError

    def alive(self):
        """存活列表"""
        raise NotImplementedError
