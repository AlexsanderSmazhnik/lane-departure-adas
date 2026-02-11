
import cv2
import numpy as np
from collections import deque


class LaneDetector:
    def __init__(self, frame_shape):
        self.h, self.w = frame_shape[:2]
        self.line_history = deque(maxlen=10)

    def detect_lines(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)

        median_val = np.median(enhanced)
        lower = int(max(0, 0.7 * median_val))
        upper = int(min(255, 1.3 * median_val))

        blur = cv2.GaussianBlur(enhanced, (5,5), 0)
        edges = cv2.Canny(blur, lower, upper)

        roi_vertices = np.array([[
            (0, self.h),
            (self.w, self.h),
            (self.w * 0.6, self.h * 0.6),
            (self.w * 0.4, self.h * 0.6)
        ]], dtype=np.int32)

        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, roi_vertices, 255)
        masked_edges = cv2.bitwise_and(edges, mask)

        lines = cv2.HoughLinesP(masked_edges, 1, np.pi/180,
                               threshold=max(30, self.h // 10),
                               minLineLength=max(50, self.h // 5),
                               maxLineGap=max(30, self.h // 15))

        return self._process_lines(lines)

    def _process_lines(self, lines):
        if lines is None:
            return self._use_history()

        left_lines = []
        right_lines = []

        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(x2 - x1) < 20:
                continue

            slope = (y2 - y1) / (x2 - x1 + 1e-6)

            if -1.5 < slope < -0.3:
                left_lines.append((x1, y1, x2, y2))
            elif 0.3 < slope < 1.5:
                right_lines.append((x1, y1, x2, y2))

        left_x = self._average_line(left_lines, 'left')
        right_x = self._average_line(right_lines, 'right')

        if left_x and right_x:
            self.line_history.append((left_x, right_x))

        return left_x, right_x

    def _average_line(self, lines, side):
        if not lines:
            return None

        weighted_x = []
        for x1, y1, x2, y2 in lines:
            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            x = min(x1, x2) if side == 'left' else max(x1, x2)
            weighted_x.append((x, length))

        if weighted_x:
            total_weight = sum(w for _, w in weighted_x)
            avg_x = int(sum(x * w for x, w in weighted_x) / total_weight)
            return avg_x
        return None

    def _use_history(self):
        if len(self.line_history) > 0:
            return self.line_history[-1]
        return None, None