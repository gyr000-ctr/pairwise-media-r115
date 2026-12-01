"""spatialhash 核心 API（初始未实现，仅标准库）。"""


class SpatialHash:
    def __init__(self, cell):
        """构造"""
        raise NotImplementedError

    def insert(self, obj, p, r):
        """插入"""
        raise NotImplementedError

    def query(self, p, r):
        """查询"""
        raise NotImplementedError
