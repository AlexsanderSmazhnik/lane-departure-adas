from collections import deque
import numpy as np

class AdaptiveConfig:
    def __init__(self):
        self.px_to_cm = None
        self.threshold_ratio = 0.25
        self.lane_width_history = deque(maxlen=30)
        self.baseline_lane_width = None

    def calibrate(self, lane_width_px):
        if lane_width_px > 0:
            self.lane_width_history.append(lane_width_px)

        if len(self.lane_width_history) >= 20 and self.baseline_lane_width is None:
            median_width = np.median(list(self.lane_width_history))
            self.baseline_lane_width = median_width
            self.px_to_cm = 350 / median_width
            print(f" Автокалибровка: {median_width:.0f}px = 350см → 1px = {self.px_to_cm:.3f}см")

    def get_threshold_cm(self):
        if self.baseline_lane_width:
            return self.baseline_lane_width * self.px_to_cm * self.threshold_ratio
        return 40