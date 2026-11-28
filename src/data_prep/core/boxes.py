from dataclasses import dataclass

import cv2
import numpy as np

STRATEGIES = ("whole-mask", "components")
MIN_CONTOUR_AREA_PX = 2  # abaixo disso é ruído de máscara

PixelBox = tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    cx: float
    cy: float
    bw: float
    bh: float

    def as_line(self) -> str:
        return f"{self.class_id} {self.cx:.6f} {self.cy:.6f} {self.bw:.6f} {self.bh:.6f}"

    def is_valid(self) -> bool:
        in_range = all(0.0 <= v <= 1.0 for v in (self.cx, self.cy, self.bw, self.bh))
        return in_range and self.bw > 0 and self.bh > 0


def mask_boxes(binary: np.ndarray, strategy: str) -> list[PixelBox]:
    if strategy == "whole-mask":
        ys, xs = np.nonzero(binary)
        if xs.size == 0:
            return []
        # +1 para bater com boundingRect (x + w)
        return [(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)]
    if strategy == "components":
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            if cv2.contourArea(contour) >= MIN_CONTOUR_AREA_PX:
                x, y, w, h = cv2.boundingRect(contour)
                boxes.append((x, y, x + w, y + h))
        return boxes
    raise ValueError(f"estratégia desconhecida: {strategy}")


def pixel_area(box: PixelBox) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def is_inside(inner: PixelBox, outer: PixelBox) -> bool:
    # encostar na borda conta como dentro
    return (inner[0] >= outer[0] and inner[1] >= outer[1]
            and inner[2] <= outer[2] and inner[3] <= outer[3])


def drop_contained(boxes: list[PixelBox]) -> tuple[list[PixelBox], list[PixelBox]]:
    # Descarta só a caixa menor quando uma está 100% dentro de outra;
    # se forem idênticas, sobra a primeira.
    kept, dropped = [], []
    for i, inner in enumerate(boxes):
        inner_area = pixel_area(inner)
        contained = False
        for j, outer in enumerate(boxes):
            if i == j or not is_inside(inner, outer):
                continue
            outer_area = pixel_area(outer)
            if outer_area > inner_area or (outer_area == inner_area and j < i):
                contained = True
                break
        (dropped if contained else kept).append(inner)
    return kept, dropped


def to_yolo(box: PixelBox, img_w: int, img_h: int) -> YoloBox:
    x1, y1, x2, y2 = box
    return YoloBox(0, ((x1 + x2) / 2) / img_w, ((y1 + y2) / 2) / img_h,
                   (x2 - x1) / img_w, (y2 - y1) / img_h)


def to_yolo_boxes(boxes: list[PixelBox], img_w: int, img_h: int) -> tuple[list[YoloBox], list[PixelBox]]:
    valid, invalid = [], []
    for box in boxes:
        yolo = to_yolo(box, img_w, img_h)
        if yolo.is_valid():
            valid.append(yolo)
        else:
            invalid.append(box)
    return valid, invalid
