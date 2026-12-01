"""hurtmap 核心 API（初始未实现，仅标准库）。"""


class HurtMap:
    def __init__(self, w, h, decay):
        """构造"""
        raise NotImplementedError

    def add(self, x, y, v):
        """累加"""
        raise NotImplementedError

    def tick(self):
        """推进"""
        raise NotImplementedError

    def normalized(self):
        """归一图"""
        raise NotImplementedError
