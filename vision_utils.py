"""OpenCV visual analysis, restricted to YOLO-identified pothole regions."""
import cv2
import numpy as np


def preprocess_image(image):
    """Legacy whole-image preprocessing helper used by test_vision.py."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    return gray, enhanced, blurred


def detect_edges(blurred):
    edges = cv2.Canny(blurred, 50, 150)
    cleaned = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return edges, cleaned


def find_contours(cleaned):
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def process_road_image(image_path):
    """Keep the existing standalone OpenCV utility available."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Could not load image. Check the image path.")
    gray, enhanced, blurred = preprocess_image(image)
    edges, cleaned = detect_edges(blurred)
    output = image.copy()
    cv2.drawContours(output, find_contours(cleaned), -1, (0, 255, 0), 2)
    return {"original": image, "grayscale": gray, "enhanced": enhanced,
            "blurred": blurred, "edges": edges, "cleaned": cleaned,
            "contours": output}


def analyse_region(crop_rgb: np.ndarray) -> dict:
    """Run contrast, denoising, edge and contour steps on a detection crop."""
    if crop_rgb is None or crop_rgb.size == 0:
        raise ValueError("Cannot analyse an empty detection region")
    if crop_rgb.ndim != 3 or crop_rgb.shape[2] != 3:
        raise ValueError("Detection region must be an RGB image")
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_view = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)
    cv2.drawContours(contour_view, contours, -1, (0, 220, 120), 1)
    # Keep a complete result schema even when Canny finds no contours.
    contour_area = float(sum((cv2.contourArea(contour) for contour in contours), 0.0))
    crop_area = int(gray.shape[0] * gray.shape[1])
    contour_boxes = [cv2.boundingRect(contour) for contour in contours]
    bbox_area = float(sum(w * h for _, _, w, h in contour_boxes))
    return {
        "gray": gray,
        "clahe": enhanced,
        "blurred": blurred,
        "edges": edges,
        "contours": contour_view,
        "edge_density": float(np.count_nonzero(edges) / edges.size * 100),
        "contour_count": len(contours),
        "contour_area": contour_area,
        "contour_bbox_area": bbox_area,
        "affected_percent": min(100.0, contour_area / crop_area * 100) if crop_area else 0.0,
    }


def detection_heatmap_overlay(image_rgb: np.ndarray, detections: list[dict], alpha: float = 0.38):
    """Build a fresh, image-sized heatmap from this image's YOLO boxes.

    Each box contributes a soft rectangular intensity field whose smoothing
    scales with that box's dimensions. Contributions add before per-image
    normalization, so overlapping detections naturally become hotter.
    Returns ``(original_copy, None)`` when there are no usable boxes.
    """
    if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Heatmap source must be an RGB image")

    height, width = image_rgb.shape[:2]
    density = np.zeros((height, width), dtype=np.float32)
    for detection in detections:
        x1 = int(np.clip(detection["X1"], 0, width))
        x2 = int(np.clip(detection["X2"], 0, width))
        y1 = int(np.clip(detection["Y1"], 0, height))
        y2 = int(np.clip(detection["Y2"], 0, height))
        box_width, box_height = x2 - x1, y2 - y1
        if box_width <= 0 or box_height <= 0:
            continue

        # Fill the complete detection, then soften its boundary proportionally
        # to the detection size. Resize explicitly to the source dimensions.
        region = np.zeros_like(density)
        cv2.rectangle(region, (x1, y1), (x2 - 1, y2 - 1), 1.0, thickness=cv2.FILLED)
        sigma_x = max(1.0, box_width * 0.12)
        sigma_y = max(1.0, box_height * 0.12)
        contribution = cv2.GaussianBlur(region, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)
        density += contribution

    maximum = float(density.max())
    if maximum <= 0:
        return image_rgb.copy(), None

    normalized = cv2.normalize(density, None, 0, 255, cv2.NORM_MINMAX)
    heat_small = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_small, cv2.COLOR_BGR2RGB)
    if heat_rgb.shape[:2] != image_rgb.shape[:2]:
        heat_rgb = cv2.resize(heat_rgb, (width, height), interpolation=cv2.INTER_LINEAR)

    # Keep zero-density road pixels untouched; blend only where detections
    # contribute, with a gentle fade at box boundaries.
    mask = np.clip(density / maximum, 0.0, 1.0)[..., None] * alpha
    overlay = (image_rgb.astype(np.float32) * (1.0 - mask) + heat_rgb.astype(np.float32) * mask)
    return np.clip(overlay, 0, 255).astype(np.uint8), heat_rgb
