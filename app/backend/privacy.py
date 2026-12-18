from pathlib import Path
import cv2
import numpy as np

CASCADES_DIR = Path(__file__).resolve().parent / "cascades"
YUNET_PATH = CASCADES_DIR / "face_detection_yunet_2023mar.onnx"
PLATE_CASCADE_PATH = CASCADES_DIR / "haarcascade_russian_plate_number.xml"

_CASCADE_CLS = getattr(cv2, "CascadeClassifier", None)
_PLATE_CASCADE = (
    _CASCADE_CLS(str(PLATE_CASCADE_PATH))
    if (_CASCADE_CLS is not None and PLATE_CASCADE_PATH.is_file())
    else None
)
_HAS_YUNET = hasattr(cv2, "FaceDetectorYN") and YUNET_PATH.is_file()


def _blur_boxes(image: np.ndarray, boxes) -> int:
    count = 0
    h, w = image.shape[:2]
    for x, y, bw, bh in boxes:
        x1, y1 = max(int(x), 0), max(int(y), 0)
        x2, y2 = min(int(x + bw), w), min(int(y + bh), h)
        if x2 <= x1 or y2 <= y1:
            continue
        roi = image[y1:y2, x1:x2]
        k = max(15, (min(bw, bh) // 3) | 1)
        image[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
        count += 1
    return count


def _detect_faces_yunet(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    if not _HAS_YUNET:
        return []
    h, w = bgr.shape[:2]
    if h < 20 or w < 20:
        return []
    detector = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (w, h), 0.72, 0.3, 50)
    _, faces = detector.detect(bgr)
    if faces is None:
        return []
    return [(int(f[0]), int(f[1]), int(f[2]), int(f[3])) for f in faces]


def _detect_plate_candidates(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    if _PLATE_CASCADE is not None and not _PLATE_CASCADE.empty():
        plates = _PLATE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(36, 14))
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in plates]

    # Morphological license-plate fallback for OpenCV 5 builds without CascadeClassifier
    h_img, w_img = gray.shape[:2]
    rect_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kern)
    grad_x = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3)
    grad_x = np.absolute(grad_x)
    max_val = float(grad_x.max()) if grad_x.size else 0.0
    if max_val <= 0:
        return []
    grad_x = (255.0 * grad_x / max_val).astype(np.uint8)
    grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
    closed = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, rect_kern)
    _, thresh = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if ch <= 0:
            continue
        aspect = cw / float(ch)
        if 2.2 <= aspect <= 5.5 and 40 <= cw <= w_img * 0.35 and 14 <= ch <= h_img * 0.15:
            if y < h_img * 0.65:  # plates typically appear in upper/mid road scene
                boxes.append((x, y, cw, ch))
    return boxes


def blur_faces_and_plates(bgr: np.ndarray) -> tuple[np.ndarray, int]:
    """Blur detected human faces and vehicle license plates for privacy."""
    out = bgr.copy()
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

    face_boxes = _detect_faces_yunet(out)
    plate_boxes = _detect_plate_candidates(gray)

    blurred_regions = _blur_boxes(out, face_boxes) + _blur_boxes(out, plate_boxes)
    return out, blurred_regions
