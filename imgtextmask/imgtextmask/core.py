"""imgtextmask 核心 API（初始未实现，仅标准库）。"""


class TextMask:
    def __init__(self, w, h):
        """构造"""
        raise NotImplementedError

    def mask(self, glyphs, size):
        """掩码"""
        raise NotImplementedError

    def coverage(self, glyph, size):
        """覆盖度"""
        raise NotImplementedError
