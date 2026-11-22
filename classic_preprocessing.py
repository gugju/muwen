"""传统模式预处理契约；Qt 可导入参数定义，OpenCV/NumPy 仅在处理时加载。"""
from __future__ import annotations

import math

# key, label, default, bounds/choices, explanation. Groups also drive the Qt form.
PARAMETERS = {
    "基础": [
        ("width", "特征宽度", 64, (32, 128, 16), "32–128，16 的倍数；改变 HOG 维数，需重新训练。"),
        ("height", "特征高度", 64, (32, 128, 16), "图/目标裁剪统一缩放，不改变原图和框坐标。"),
        ("interpolation", "缩放插值", "area", [("面积", "area"), ("线性", "linear"), ("最近邻", "nearest")], "面积适合缩小；最近邻保留硬边但可能锯齿。"),
        ("use_color", "保留 HSV 颜色特征", True, None, "关闭即灰度特征模式；HOG 始终使用灰度，HSV 支路置零。"),
        ("contrast", "对比度 α", 1.0, (0.1, 3.0, .1), "clip(α × 像素 + β, 0, 255)，不是取绝对值。"),
        ("brightness", "亮度 β", 0, (-100, 100, 1), "与对比度共同作用于颜色与灰度支路。"),
        ("blur", "去噪方法", "none", [("关闭", "none"), ("高斯", "gaussian"), ("中值", "median")], "去噪作用于缩放后的颜色图；过强会丢失纹理。"),
        ("blur_kernel", "去噪核大小", 3, (3, 15, 2), "奇数 3–15；中值滤波无 σ 参数。"),
        ("blur_sigma", "高斯 σ", 0.0, (0.0, 10.0, .1), "0 表示由核大小自动计算。"),
        ("clahe", "启用 CLAHE", False, None, "对 Lab 亮度通道做局部对比度增强，保留颜色信息。"),
        ("clahe_clip", "CLAHE 限幅", 2.0, (0.1, 10.0, .1), "限幅越大局部对比度越强，也可能放大噪点。"),
        ("clahe_grid", "CLAHE 网格", 8, (2, 16, 1), "每个方向的网格数量，不是像素核大小。"),
    ],
    "灰度 / 掩膜": [
        ("threshold", "二值化方法", "none", [("关闭", "none"), ("固定阈值", "fixed"), ("Otsu 自动", "otsu"), ("自适应均值", "adaptive_mean"), ("自适应高斯", "adaptive_gaussian")], "仅改变 HOG 灰度支路，不把 HSV 颜色直方图二值化。"),
        ("threshold_value", "固定阈值", 127, (0, 255, 1), "只在固定阈值方式生效。"),
        ("inverse", "反向二值化", False, None, "白底黑目标常用；只对已启用的二值化生效。"),
        ("adaptive_block", "自适应邻域", 11, (3, 51, 2), "奇数且大于 1；在特征尺寸的像素网格上计算。"),
        ("adaptive_c", "自适应 C", 2.0, (-30.0, 30.0, 1.0), "局部阈值 = 局部统计值 − C。"),
        ("hsv_enabled", "启用 HSV 范围", False, None, "8 位 OpenCV：H 0–179，S/V 0–255；筛选颜色直方图与灰度支路。H 下限大于上限表示跨 0 的红色范围。"),
        ("h_min", "H 下限", 0, (0, 179, 1), "例如红色可用 H 170–10，跨越色环起点。"),
        ("h_max", "H 上限", 179, (0, 179, 1), "普通范围 H 下限 ≤ 上限；反之取两端的并集。"),
        ("s_min", "S 下限", 0, (0, 255, 1), "饱和度下限必须不大于上限。"),
        ("s_max", "S 上限", 255, (0, 255, 1), "饱和度；灰白区域通常较低。"),
        ("v_min", "V 下限", 0, (0, 255, 1), "明度下限必须不大于上限。"),
        ("v_max", "V 上限", 255, (0, 255, 1), "明度；暗区通常较低。"),
    ],
    "形态 / 边缘": [
        ("morph", "形态学操作", "none", [("关闭", "none"), ("开运算 · 去小点", "open"), ("闭运算 · 补小洞", "close"), ("腐蚀", "erode"), ("膨胀", "dilate")], "仅作用于 HOG 灰度支路；二值掩膜上更直观，也支持灰度形态学。"),
        ("morph_shape", "形态核形状", "ellipse", [("椭圆", "ellipse"), ("矩形", "rect"), ("十字", "cross")], "大核可能合并相邻目标或抹掉小目标。"),
        ("morph_kernel", "形态核大小", 3, (1, 15, 2), "奇数 1–15，按特征尺寸像素计算。"),
        ("morph_iterations", "形态迭代次数", 1, (1, 5, 1), "重复操作次数，过大会破坏目标。"),
        ("canny", "启用 Canny", False, None, "最后把 HOG 输入变成边缘图，不改变 HSV 支路。"),
        ("canny_low", "Canny 低阈值", 50, (0, 255, 1), "必须小于高阈值。"),
        ("canny_high", "Canny 高阈值", 150, (0, 255, 1), "越大留下的边缘越少；并非识别分数。"),
    ],
    "定位过滤": [
        ("filter_enabled", "启用轮廓过滤", False, None, "只过滤 SVM 定位候选，不负责产生新框；训练验证与预测一致。需启用二值化、HSV 或 Canny。整图分类忽略此项。"),
        ("min_area", "最小轮廓面积", 0.0, (0.0, 10000000.0, 10.0), "映射到原图的像素²；至少一个轮廓同时满足所有条件才保留候选。"),
        ("aspect_min", "最小宽高比", 0.0, (0.0, 100.0, .1), "轮廓外接框宽/高（原图比例）。"),
        ("aspect_max", "最大宽高比", 10.0, (0.1, 100.0, .1), "宽高比上界；不是 SVM 滑窗尺寸参数。"),
        ("min_circularity", "最小圆度", 0.0, (0.0, 1.0, .05), "4π × 面积 / 周长²；越接近 1 越圆。"),
        ("min_fill", "最小填充率", 0.0, (0.0, 1.0, .05), "轮廓面积 / 外接矩形面积；0 表示不限制。"),
    ],
}
DEFAULTS = {key: default for group in PARAMETERS.values() for key, _, default, _, _ in group}


def validate_preprocessing(value=None):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - set(DEFAULTS):
        raise ValueError("预处理配置必须是对象且不能含未知参数")
    config = dict(DEFAULTS, **value)
    for group in PARAMETERS.values():
        for key, title, default, bounds, _ in group:
            val = config[key]
            if type(default) is bool:
                valid = type(val) is bool
            elif type(default) is str:
                valid = isinstance(val, str) and val in [item[1] for item in bounds]
            else:
                valid = (type(val) is int if type(default) is int else type(val) in (int, float))
                valid = valid and math.isfinite(val) and bounds[0] <= val <= bounds[1]
            if not valid:
                raise ValueError(f"预处理参数「{title}」无效或超出范围")
    for key in ("blur_kernel", "adaptive_block", "morph_kernel"):
        if config[key] % 2 != 1:
            raise ValueError("去噪核、自适应邻域、形态核必须为奇数")
    if config["width"] % 16 or config["height"] % 16:
        raise ValueError("特征宽高必须是 16 的倍数")
    if config["s_min"] > config["s_max"] or config["v_min"] > config["v_max"]:
        raise ValueError("HSV 的 S/V 下限不能大于上限")
    if config["canny_low"] >= config["canny_high"]:
        raise ValueError("Canny 低阈值必须小于高阈值")
    if config["aspect_min"] > config["aspect_max"]:
        raise ValueError("最小宽高比不能大于最大宽高比")
    if config["filter_enabled"] and not (config["threshold"] != "none" or config["hsv_enabled"] or config["canny"]):
        raise ValueError("轮廓过滤需要先启用二值化、HSV 范围或 Canny")
    return config


def feature_size(config):
    return ((config["width"] - 16) // 8 + 1) * ((config["height"] - 16) // 8 + 1) * 36 + 128


class Preprocessor:
    def __init__(self, config=None):
        self.config = validate_preprocessing(config)

    def process(self, frame):
        """返回调整后的颜色图、最终 HOG 灰度图、HSV 掩膜；不修改输入。"""
        import cv2
        import numpy as np
        p = self.config
        if frame is None or not frame.size:
            raise ValueError("目标裁剪为空")
        interpolation = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}[p["interpolation"]]
        color = cv2.resize(frame, (p["width"], p["height"]), interpolation=interpolation)
        if p["contrast"] != 1 or p["brightness"] != 0:
            color = np.clip(color.astype(np.float32) * p["contrast"] + p["brightness"], 0, 255).astype(np.uint8)
        if p["blur"] == "gaussian":
            color = cv2.GaussianBlur(color, (p["blur_kernel"], p["blur_kernel"]), p["blur_sigma"])
        elif p["blur"] == "median":
            color = cv2.medianBlur(color, p["blur_kernel"])
        if p["clahe"]:
            lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.createCLAHE(p["clahe_clip"], (p["clahe_grid"], p["clahe_grid"])).apply(lab[:, :, 0])
            color = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        mask = None
        if p["hsv_enabled"]:
            hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
            def hue_range(low, high):
                return cv2.inRange(hsv, (low, p["s_min"], p["v_min"]), (high, p["s_max"], p["v_max"]))
            mask = hue_range(p["h_min"], p["h_max"]) if p["h_min"] <= p["h_max"] else cv2.bitwise_or(hue_range(0, p["h_max"]), hue_range(p["h_min"], 179))
        mode = cv2.THRESH_BINARY_INV if p["inverse"] else cv2.THRESH_BINARY
        if p["threshold"] in ("fixed", "otsu"):
            flags = mode | (cv2.THRESH_OTSU if p["threshold"] == "otsu" else 0)
            gray = cv2.threshold(gray, p["threshold_value"], 255, flags)[1]
        elif p["threshold"].startswith("adaptive_"):
            method = cv2.ADAPTIVE_THRESH_MEAN_C if p["threshold"] == "adaptive_mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
            gray = cv2.adaptiveThreshold(gray, 255, method, mode, p["adaptive_block"], p["adaptive_c"])
        if mask is not None:
            gray = cv2.bitwise_and(gray, mask)
        if p["morph"] != "none":
            shape = {"ellipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}[p["morph_shape"]]
            kernel = cv2.getStructuringElement(shape, (p["morph_kernel"], p["morph_kernel"]))
            operation = {"open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE, "erode": cv2.MORPH_ERODE, "dilate": cv2.MORPH_DILATE}[p["morph"]]
            gray = cv2.morphologyEx(gray, operation, kernel, iterations=p["morph_iterations"])
        if p["canny"]:
            gray = cv2.Canny(gray, p["canny_low"], p["canny_high"])
        return color, gray, mask

    def accepts(self, frame, original_scale=(1.0, 1.0)):
        """定位后处理：最终灰度支路的非零轮廓；几何条件映射回原图。"""
        import cv2
        import numpy as np
        p = self.config
        if not p["filter_enabled"]:
            return True
        _, gray, _ = self.process(frame)
        contours = cv2.findContours((gray > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        sx = frame.shape[1] * original_scale[0] / p["width"]
        sy = frame.shape[0] * original_scale[1] / p["height"]
        for contour in contours:
            mapped = contour.astype(np.float32) * np.array([sx, sy], dtype=np.float32)
            area = cv2.contourArea(mapped)
            perimeter = cv2.arcLength(mapped, True)
            _, _, w, h = cv2.boundingRect(contour)
            ratio = w * sx / (h * sy)
            circularity = min(1.0, 4 * math.pi * area / max(perimeter ** 2, 1e-12))
            fill = area / max(w * sx * h * sy, 1e-12)
            if area >= p["min_area"] and p["aspect_min"] <= ratio <= p["aspect_max"] and circularity >= p["min_circularity"] and fill >= p["min_fill"]:
                return True
        return False
