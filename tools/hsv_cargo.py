"""从同一张 BGR 图像识别四类物资，供离线算法选型实验使用。"""
import cv2
import numpy as np


class HsvCargo:
    """用浅灰箱面和有色图案找轮廓，按轮廓内的色彩及深灰印刷面积判类。"""

    def __init__(self, min_area=48, color_fraction=.01):
        self.min_area = min_area
        self.color_fraction = color_fraction
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def detect(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (35, 62, 28), (85, 255, 255))
        blue = cv2.inRange(hsv, (92, 68, 23), (132, 255, 255))
        red = cv2.inRange(hsv, (0, 68, 25), (8, 255, 255)) | cv2.inRange(
            hsv, (170, 68, 25), (179, 255, 255))
        neutral = cv2.inRange(hsv, (0, 0, 40), (179, 21, 253))
        dark_ink = cv2.inRange(hsv, (0, 0, 30), (179, 23, 113))
        mask = cv2.morphologyEx(neutral | green | blue | red, cv2.MORPH_CLOSE, self.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if area < self.min_area or min(w, h) < 4 or area < .24 * w * h:
                continue
            # 计数限于本条轮廓，避免将外接框里其他箱子的图案计入。
            inside = np.zeros((h, w), np.uint8)
            cv2.drawContours(inside, [contour], -1, 255, cv2.FILLED, offset=(-x, -y))
            patch = np.s_[y:y+h, x:x+w]
            pixels = cv2.countNonZero(inside)
            votes = [cv2.countNonZero(ink[patch] & inside) for ink in (green, blue, red)]
            winner = int(np.argmax(votes))
            fraction = votes[winner] / pixels
            if votes[winner] >= 4 and fraction >= self.color_fraction:
                cls = (0, 2, 3)[winner]
            else:
                fraction = cv2.countNonZero(dark_ink[patch] & inside) / pixels
                if fraction < .025 or cv2.countNonZero(neutral[patch] & inside) < .30 * pixels:
                    continue
                cls = 1
            # 排序分值用于一对一匹配；颜色占比不解释成神经网络概率。
            boxes.append((x, y, x+w, y+h, fraction, cls))
        return np.asarray(boxes, dtype=np.float32).reshape(-1, 6)
