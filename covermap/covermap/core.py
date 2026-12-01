"""covermap 核心 API（初始未实现，仅标准库）。"""


class CoverMap:
    def __init__(self, w, h):
        """构造"""
        raise NotImplementedError

    def build(self, covers):
        """建图"""
        raise NotImplementedError

    def best(self, x, y):
        """最佳掩体"""
        raise NotImplementedError
