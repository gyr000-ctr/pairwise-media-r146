"""imgtextwarp 核心 API（初始未实现，仅标准库）。"""


class TextWarp:
    def __init__(self, order):
        """构造"""
        raise NotImplementedError

    def warp(self, text, path):
        """变形"""
        raise NotImplementedError

    def spacing(self, path, n):
        """间距"""
        raise NotImplementedError
