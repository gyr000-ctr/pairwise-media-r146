"""imgfontatlas 核心 API（初始未实现，仅标准库）。"""


class FontAtlas:
    def __init__(self, page_w, page_h):
        """构造"""
        raise NotImplementedError

    def add(self, ch, size):
        """加字形"""
        raise NotImplementedError

    def pages(self):
        """页数"""
        raise NotImplementedError
