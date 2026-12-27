"""Full frame YOLO11 pose corroboration for the cooperative motion gate."""
import cv2
import numpy as np


def detect(session, image):
    h, w = image.shape[:2]
    side = 640
    scale = min(side / w, side / h)
    x, y = (side - round(w * scale)) // 2, (side - round(h * scale)) // 2
    canvas = np.full((side, side, 3), 114, dtype=np.uint8)
    thumb = cv2.resize(image, (round(scale * w), round(scale * h)))
    canvas[y:y+len(thumb), x:x+thumb.shape[1]] = thumb
    batch = cv2.dnn.blobFromImage(canvas, 1/255., swapRB=True)
    pred = session.run(None, {session.get_inputs()[0].name: batch})[0][0]
    if pred.shape[0] != 56:
        raise ValueError("expected 17 COCO keypoints")
    rows = pred.T[pred[4] >= .10]
    boxes = rows[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    for i in cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), .10, .5):
        left, top, width, height = boxes[i]
        box = ((left-x)/(scale*w), (top-y)/(scale*h), (left+width-x)/(scale*w), (top+height-y)/(scale*h))
        yield box, rows[i, 5:].reshape(17, 3)
