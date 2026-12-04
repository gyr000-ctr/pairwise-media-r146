"""imgtextsharpen 核心 API（初始未实现，仅标准库）。"""


class TextSharpen:
    def __init__(self, amount, halo_thresh):
        """构造"""
        raise NotImplementedError

    def apply(self, image, mask):
        """锐化"""
        raise NotImplementedError

    def contrast(self, image, mask):
        """对比度"""
        raise NotImplementedError
