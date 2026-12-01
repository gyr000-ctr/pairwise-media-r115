"""perception 核心 API（初始未实现，仅标准库）。"""


class Perception:
    def __init__(self, fov, range_m, decay):
        """构造"""
        raise NotImplementedError

    def update(self, pos, dirn, targets, obstacles):
        """更新"""
        raise NotImplementedError

    def visible(self):
        """可见集合"""
        raise NotImplementedError
