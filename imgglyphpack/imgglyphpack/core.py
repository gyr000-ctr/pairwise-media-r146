"""imgglyphpack 核心 API（初始未实现，仅标准库）。"""


class GlyphPack:
    def __init__(self, width):
        """构造"""
        raise NotImplementedError

    def pack(self, rects):
        """打包"""
        raise NotImplementedError

    def height(self):
        """页高"""
        raise NotImplementedError
