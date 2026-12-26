
# ==========================================================
# AI TRAFFIC MONITOR
# Vehicle Detection + Tracking + Line Crossing
# + PIXEL-BASED SPEED ESTIMATION
# ==========================================================

# Initialize PyTorch before TorchVision
import torch
import torch._dynamo.utils
import torchvision


import cv2
import time
import math
import numpy as np
from pathlib import Path
from tracking.vehicle_tracker import VehicleTracker

from license_plate.plate_detector import LicensePlateDetector
from license_plate.plate_recognizer import LicensePlateRecognizer
from license_plate.utils import PlateReadingAggregator


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT_DIR / "models" / "weights" / "yolov8n.pt"

VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

LINE_POSITION = 0.72
CONFIDENCE = 0.35

# Road-zone polygon coordinates (3840 x 2160)
# Road zone: stops before the pedestrian crossing
ROAD_ZONE = [
    (850, 1327),
    (1872, 1237),
    (3840, 1448),
    (3840, 1700),
    (750, 1600)
]

MAX_DISPLAY_WIDTH = 1100
MAX_DISPLAY_HEIGHT = 650

# Speed smoothing factor
SPEED_ALPHA = 0.35

# Run the comparatively expensive plate detector once every N frames.
PLATE_DETECTION_INTERVAL = 5
PLATE_CONFIDENCE = 0.35


# ==========================================================
# 2. PATH HANDLING
# ==========================================================

def resolve_path(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT_DIR / path

    return path


# ==========================================================
# 3. SAFE INTEGER COORDINATES
# ==========================================================

def point(x, y):
    return int(round(x)), int(round(y))


def draw_text(
    image,
    text,
    position,
    font_scale,
    color,
    thickness
):

    cv2.putText(
        image,
        text,
        point(*position),
        cv2.FONT_HERSHEY_SIMPLEX,
        float(font_scale),
        color,
        int(thickness),
        cv2.LINE_AA
    )


# ==========================================================
# 4. SPEED ESTIMATION FUNCTION
# ==========================================================

def calculate_speed(
    track_id,
    center_x,
    center_y,
    frame_number,
    video_fps,
    previous_centers,
    vehicle_speeds
):
    """
    Calculate smoothed pixel speed in pixels per second.

    This is image-plane movement, NOT real-world km/h.
    """

    current_center = (center_x, center_y)

    previous = previous_centers.get(track_id)

    if previous is not None:

        old_x, old_y, old_frame = previous

        frame_difference = frame_number - old_frame

        if frame_difference > 0 and video_fps > 0:

            elapsed_seconds = frame_difference / video_fps

            distance_pixels = math.hypot(
                center_x - old_x,
                center_y - old_y
            )

            raw_speed = distance_pixels / elapsed_seconds

            old_speed = vehicle_speeds.get(track_id)

            if old_speed is None:

                smoothed_speed = raw_speed

            else:

                smoothed_speed = (
                    SPEED_ALPHA * raw_speed
                    + (1 - SPEED_ALPHA) * old_speed
                )

            vehicle_speeds[track_id] = smoothed_speed

    previous_centers[track_id] = (
        current_center[0],
        current_center[1],
        frame_number
    )

    return vehicle_speeds.get(track_id)


# ==========================================================
# 5. MAIN DETECTION FUNCTION
# ==========================================================

def run_detection(video_source, output_path):

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )
    device = 0 if torch.cuda.is_available() else "cpu"

    print("\nLoading shared vehicle tracking engine...")
    print(f"Device: {device}")

    tracker_engine = VehicleTracker(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE,
        device=device
    )


    # ======================================================
    # LICENSE PLATE RECOGNITION INITIALIZATION
    # ======================================================

    print("\\nLoading license plate detector...")
    plate_detector = LicensePlateDetector(
        model_path=str(ROOT_DIR / "models" / "weights" / "license_plate_detector.pt"),
        confidence=PLATE_CONFIDENCE
    )

    print("Loading license plate OCR...")
    plate_recognizer = LicensePlateRecognizer(
        languages=["en"],
        use_gpu=torch.cuda.is_available()
    )

    plate_aggregator = PlateReadingAggregator(
        similarity_threshold=0.82,
        min_readings=2
    )

    if str(video_source) == "0":
        source = 0
    else:
        source = str(resolve_path(video_source))

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {source}"
        )

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video dimensions.")

    video_fps = cap.get(cv2.CAP_PROP_FPS)

    if video_fps <= 0:
        video_fps = 30.0

    # ======================================================
    # 6. OUTPUT VIDEO
    # ======================================================

    output_path = resolve_path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        video_fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not create output video: {output_path}"
        )

    # ======================================================
    # 7. DISPLAY AND FONT SCALING
    # ======================================================

    display_scale = min(
        MAX_DISPLAY_WIDTH / width,
        MAX_DISPLAY_HEIGHT / height,
        1.0
    )

    ui_scale = 1.0 / display_scale

    ID_FONT = 0.75 * ui_scale
    ID_THICKNESS = max(2, round(2 * ui_scale))

    DASH_FONT = 0.75 * ui_scale
    DASH_THICKNESS = max(2, round(2 * ui_scale))

    TITLE_FONT = 0.95 * ui_scale
    TITLE_THICKNESS = max(3, round(3 * ui_scale))

    BOX_THICKNESS = max(2, round(3 * ui_scale))
    LINE_THICKNESS = max(2, round(3 * ui_scale))

    # Compact dashboard proportions matching the supplied reference.
    PANEL_WIDTH = min(int(440 * ui_scale), int(width * 0.42), width - 20)
    PANEL_HEIGHT = min(int(350 * ui_scale), int(height * 0.56), height - 20)

    # ======================================================
    # 8. TRACKING, COUNTING AND SPEED VARIABLES
    # ======================================================

    previous_positions = {}

    counted_track_ids = set()

    # Previous vehicle center and frame number
    previous_centers = {}

    # Smoothed speed for each tracker ID
    vehicle_speeds = {}

    # Stable/most recent plate readings, keyed by ByteTrack vehicle ID.
    plate_results_by_track = {}

    crossed_counts = {
        name: 0 for name in VEHICLE_CLASSES.values()
    }

    current_counts = {
        name: 0 for name in VEHICLE_CLASSES.values()
    }


    line_y = int(height * LINE_POSITION)

    previous_time = time.perf_counter()

    processed_frames = 0

    print("\nVehicle detection and tracking started!")
    print("Tracker: ByteTrack")
    print("Speed estimation: Pixels per second")
    print(f"Video FPS: {video_fps:.2f}")
    print(f"Counting line: {LINE_POSITION * 100:.0f}%")
    print("Press Q to stop the video.\n")

    # ======================================================
    # 9. PROCESS VIDEO FRAMES
    # ======================================================

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            processed_frames += 1

            result = tracker_engine.track(frame)

            annotated_frame = frame.copy()

            current_counts = {
                name: 0 for name in VEHICLE_CLASSES.values()
            }
            # Road-zone vehicle counts
            zone_counts = {
                name: 0 for name in VEHICLE_CLASSES.values()
            }

            zone_track_ids = set()

            # ==================================================
            # ROAD ZONE VISUALIZATION
            # ==================================================

            # Scale reference coordinates to actual video dimensions
            zone_points = np.array(
                [
                    [
                        int(x * width / 3840),
                        int(y * height / 2160)
                    ]
                    for x, y in ROAD_ZONE
                ],
                dtype=np.int32
            )

            # Transparent polygon fill
            zone_overlay = annotated_frame.copy()

            cv2.fillPoly(
                zone_overlay,
                [zone_points],
                (255, 0, 0)
            )

            annotated_frame = cv2.addWeighted(
                zone_overlay,
                0.20,
                annotated_frame,
                0.80,
                0
            )

            # Polygon border
            cv2.polylines(
                annotated_frame,
                [zone_points],
                True,
                (255, 0, 255),
                max(3, int(5 * ui_scale))
            )

            # ==================================================
            # 10. PROCESS TRACKED VEHICLES
            # ==================================================

            if (
                result.boxes is not None
                and result.boxes.id is not None
            ):

                class_ids = (
                    result.boxes.cls.int().cpu().tolist()
                )

                track_ids = (
                    result.boxes.id.int().cpu().tolist()
                )

                boxes = (
                    result.boxes.xyxy.cpu().tolist()
                )

                confidences = (
                    result.boxes.conf.cpu().tolist()
                )

                # ==================================================
                # LICENSE PLATE DETECTION + VEHICLE ASSOCIATION
                # ==================================================
                # Run plate detection periodically to limit GPU/CPU load.
                # A plate is associated only when its centre lies inside
                # a tracked vehicle's bounding box.
                if processed_frames % PLATE_DETECTION_INTERVAL == 0:
                    _, detected_plates = plate_detector.detect(frame)

                    for plate in detected_plates:
                        px1, py1, px2, py2 = plate["bbox"]
                        plate_center_x = (px1 + px2) / 2.0
                        plate_center_y = (py1 + py2) / 2.0

                        matching_vehicles = []

                        for vehicle_id, vehicle_box in zip(track_ids, boxes):
                            vx1, vy1, vx2, vy2 = vehicle_box

                            if (
                                vx1 <= plate_center_x <= vx2
                                and vy1 <= plate_center_y <= vy2
                            ):
                                vehicle_area = max(
                                    1.0, (vx2 - vx1) * (vy2 - vy1)
                                )
                                matching_vehicles.append(
                                    (vehicle_area, vehicle_id)
                                )

                        if not matching_vehicles:
                            continue

                        # If boxes overlap, choose the smallest containing
                        # vehicle box as the most specific association.
                        matching_vehicles.sort(key=lambda item: item[0])
                        matched_track_id = matching_vehicles[0][1]

                        ocr_result = plate_recognizer.recognize(
                            plate["crop"]
                        )

                        best_reading = plate_aggregator.add_reading(
                            matched_track_id,
                            ocr_result
                        )

                        if best_reading["text"]:
                            plate_results_by_track[matched_track_id] = (
                                best_reading
                            )

                            print(
                                f"Plate reading | Vehicle ID: {matched_track_id} "
                                f"| Text: {best_reading['text']} "
                                f"| Confidence: {best_reading['confidence']:.2f} "
                                f"| Reads: {best_reading['read_count']} "
                                f"| Stable: {best_reading['stable']}"
                            )

                # Track label positions to prevent overlapping
                occupied_label_rects = []

                for class_id, track_id, box, confidence in zip(
                    class_ids,
                    track_ids,
                    boxes,
                    confidences
                ):

                    class_name = VEHICLE_CLASSES.get(class_id)

                    if class_name is None:
                        continue

                    current_counts[class_name] += 1

                    x1, y1, x2, y2 = map(int, box)

                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)

                    # Check whether vehicle centre is inside road zone
                    inside_zone = cv2.pointPolygonTest(
                        zone_points,
                        (float(center_x), float(center_y)),
                        False
                    ) >= 0

                    if inside_zone:
                        zone_counts[class_name] += 1
                        zone_track_ids.add(track_id)

                    # ==================================================
                    # 11. SPEED ESTIMATION
                    # ==================================================

                    speed = calculate_speed(
                        track_id=track_id,
                        center_x=center_x,
                        center_y=center_y,
                        frame_number=processed_frames,
                        video_fps=video_fps,
                        previous_centers=previous_centers,
                        vehicle_speeds=vehicle_speeds
                    )

                    if speed is None:

                        speed_label = "Speed: --"

                    else:

                        speed_label = (
                            f"Speed: {speed:.0f} px/s"
                        )

                    # ==================================================
                    # 12. LINE CROSSING COUNTING
                    # ==================================================

                    previous_y = previous_positions.get(track_id)

                    if previous_y is not None:

                        crossed_line = (
                            (previous_y < line_y <= center_y)
                            or
                            (previous_y > line_y >= center_y)
                        )

                        if (
                            crossed_line
                            and track_id not in counted_track_ids
                        ):

                            counted_track_ids.add(track_id)

                            crossed_counts[class_name] += 1

                            print(
                                f"Vehicle crossed: "
                                f"{class_name}, ID: {track_id}"
                            )

                    previous_positions[track_id] = center_y

                    # ==================================================
                    # 13. DRAW VEHICLE BOUNDING BOX
                    # ==================================================

                    cv2.rectangle(
                        annotated_frame,
                        point(x1, y1),
                        point(x2, y2),
                        (0, 255, 0),
                        int(BOX_THICKNESS)
                    )

                    # Compact two-line label styled like the reference.
                    speed_value = "--" if speed is None else f"{speed:.0f}"
                    label_line_1 = f"ID: {track_id} | {class_name}"
                    label_line_2 = f"{speed_value} px/s"

                    label_font = 0.46 * ui_scale
                    label_thickness = max(2, int(2 * ui_scale))
                    padding = max(5, int(7 * ui_scale))
                    gap = max(5, int(9 * ui_scale))
                    line_gap = max(2, int(3 * ui_scale))

                    size1, base1 = cv2.getTextSize(
                        label_line_1, cv2.FONT_HERSHEY_SIMPLEX,
                        label_font, label_thickness
                    )
                    size2, base2 = cv2.getTextSize(
                        label_line_2, cv2.FONT_HERSHEY_SIMPLEX,
                        label_font, label_thickness
                    )
                    label_width = max(size1[0], size2[0]) + padding * 2
                    label_height = (
                        size1[1] + size2[1] + base1 + base2
                        + line_gap + padding * 2
                    )

                    center_x = int((x1 + x2 - label_width) / 2)
                    center_y = int((y1 + y2 - label_height) / 2)
                    candidates = [
                        (center_x, y1 - label_height - gap),
                        (x1, y1 - label_height - gap),
                        (x2 - label_width, y1 - label_height - gap),
                        (center_x, y2 + gap),
                        (x1 - label_width - gap, center_y),
                        (x2 + gap, center_y),
                    ]

                    for row in range(1, 7):
                        offset = row * (label_height + gap)
                        candidates.extend([
                            (center_x, y1 - label_height - gap - offset),
                            (center_x, y2 + gap + offset),
                        ])

                    chosen_position = None
                    for candidate_x, candidate_y in candidates:
                        candidate_x, candidate_y = int(candidate_x), int(candidate_y)
                        if (
                            candidate_x < 0 or candidate_y < 0
                            or candidate_x + label_width >= width
                            or candidate_y + label_height >= height
                        ):
                            continue

                        rect = (
                            candidate_x, candidate_y,
                            candidate_x + label_width,
                            candidate_y + label_height
                        )
                        overlaps_existing = any(
                            rect[0] < old_rect[2] and rect[2] > old_rect[0]
                            and rect[1] < old_rect[3] and rect[3] > old_rect[1]
                            for old_rect in occupied_label_rects
                        )
                        overlaps_dashboard = (
                            rect[0] < PANEL_WIDTH + int(12 * ui_scale)
                            and rect[1] < PANEL_HEIGHT + int(12 * ui_scale)
                        )
                        if not overlaps_existing and not overlaps_dashboard:
                            chosen_position = (candidate_x, candidate_y)
                            break

                    # Skip a label if there is no free space instead of
                    # allowing multiple labels to cover one another.
                    if chosen_position is not None:
                        label_x, label_y = chosen_position
                        occupied_label_rects.append((
                            label_x, label_y,
                            label_x + label_width, label_y + label_height
                        ))
                        cv2.rectangle(
                            annotated_frame,
                            point(label_x, label_y),
                            point(label_x + label_width, label_y + label_height),
                            (0, 105, 0), -1
                        )
                        text_x = label_x + padding
                        first_baseline = label_y + padding + size1[1]
                        second_baseline = first_baseline + base1 + line_gap + size2[1]
                        draw_text(
                            annotated_frame, label_line_1,
                            (text_x, first_baseline),
                            label_font, (255, 255, 255), label_thickness
                        )
                        draw_text(
                            annotated_frame, label_line_2,
                            (text_x, second_baseline),
                            label_font, (255, 255, 255), label_thickness
                        )

                    # Show the latest OCR reading for this ByteTrack ID.
                    plate_info = plate_results_by_track.get(track_id)

                    if plate_info and plate_info.get("text"):
                        plate_text = plate_info["text"]
                        stable_mark = " *" if plate_info.get("stable") else ""
                        plate_label = f"PLATE: {plate_text}{stable_mark}"

                        plate_font = 0.43 * ui_scale
                        plate_thickness = max(2, int(2 * ui_scale))
                        plate_size = cv2.getTextSize(
                            plate_label,
                            cv2.FONT_HERSHEY_SIMPLEX,
                            plate_font,
                            plate_thickness
                        )[0]

                        plate_x = max(0, min(x1, width - plate_size[0] - 14))
                        plate_y = min(
                            height - plate_size[1] - 12,
                            max(plate_size[1] + 12, y2 + int(8 * ui_scale))
                        )

                        cv2.rectangle(
                            annotated_frame,
                            (plate_x, plate_y - plate_size[1] - int(7 * ui_scale)),
                            (plate_x + plate_size[0] + int(12 * ui_scale), plate_y + int(5 * ui_scale)),
                            (20, 20, 20),
                            -1
                        )

                        draw_text(
                            annotated_frame,
                            plate_label,
                            (plate_x + int(6 * ui_scale), plate_y),
                            plate_font,
                            (0, 255, 255),
                            plate_thickness
                        )

            # TRAFFIC DENSITY CALCULATION
            # ==================================================

            zone_vehicle_total = len(zone_track_ids)

            if zone_vehicle_total <= 5:
                traffic_density = "LOW"
                density_color = (0, 255, 0)

            elif zone_vehicle_total <= 15:
                traffic_density = "MEDIUM"
                density_color = (0, 255, 255)

            else:
                traffic_density = "HIGH"
                density_color = (0, 0, 255)
            # ==================================================
            # 14. FPS CALCULATION
            # ==================================================

            current_time = time.perf_counter()

            elapsed = current_time - previous_time

            fps = 1 / elapsed if elapsed > 0 else 0

            previous_time = current_time

            # ==================================================
            # 15. DRAW COUNTING LINE
            # ==================================================

            cv2.line(
                annotated_frame,
                point(0, line_y),
                point(width - 1, line_y),
                (0, 255, 255),
                int(LINE_THICKNESS)
            )

            # Small counting-line tag and arrow on the left.
            count_text = "COUNTING LINE"
            count_font = 0.43 * ui_scale
            count_thickness = max(2, int(2 * ui_scale))
            count_size = cv2.getTextSize(
                count_text, cv2.FONT_HERSHEY_SIMPLEX,
                count_font, count_thickness
            )[0]
            count_x = int(22 * ui_scale)
            count_baseline = max(int(42 * ui_scale), int(line_y - 22 * ui_scale))
            count_pad_x = int(8 * ui_scale)
            count_pad_y = int(6 * ui_scale)
            tag_top = (count_x, count_baseline - count_size[1] - count_pad_y)
            tag_bottom = (
                count_x + count_size[0] + 2 * count_pad_x,
                count_baseline + count_pad_y
            )
            cv2.rectangle(annotated_frame, tag_top, tag_bottom, (0, 0, 0), -1)
            cv2.rectangle(
                annotated_frame, tag_top, tag_bottom,
                (0, 230, 255), max(2, int(2 * ui_scale))
            )
            draw_text(
                annotated_frame, count_text,
                (count_x + count_pad_x, count_baseline),
                count_font, (0, 240, 255), count_thickness
            )
            cv2.arrowedLine(
                annotated_frame,
                (tag_bottom[0] + int(5 * ui_scale), line_y - int(14 * ui_scale)),
                (tag_bottom[0] + int(58 * ui_scale), line_y - int(14 * ui_scale)),
                (0, 230, 255), max(2, int(3 * ui_scale)), tipLength=0.35
            )


            # ==================================================
            # ==================================================
            # 16. COMPACT REFERENCE-STYLE DASHBOARD
            # ==================================================

            panel_left = int(12 * ui_scale)
            panel_top = int(12 * ui_scale)
            panel_right = min(width - 1, panel_left + PANEL_WIDTH)
            panel_bottom = min(height - 1, panel_top + PANEL_HEIGHT)

            panel_overlay = annotated_frame.copy()
            cv2.rectangle(
                panel_overlay, (panel_left, panel_top),
                (panel_right, panel_bottom), (8, 10, 15), -1
            )
            panel_slice = (
                slice(panel_top, panel_bottom + 1),
                slice(panel_left, panel_right + 1)
            )
            annotated_frame[panel_slice] = cv2.addWeighted(
                panel_overlay[panel_slice], 0.80,
                annotated_frame[panel_slice], 0.20, 0
            )

            white = (245, 245, 245)
            yellow = (0, 235, 255)
            cyan = (255, 205, 70)
            divider_color = (155, 155, 155)

            pad_x = int(20 * ui_scale)
            left_x = panel_left + pad_x
            right_x = panel_right - pad_x
            content_width = max(1, right_x - left_x)

            title_font = 0.72 * ui_scale
            subtitle_font = 0.42 * ui_scale
            name_font = 0.31 * ui_scale
            count_font = 0.82 * ui_scale
            section_font = 0.43 * ui_scale
            total_font = 1.00 * ui_scale

            title_thick = max(2, int(2.5 * ui_scale))
            subtitle_thick = max(2, int(1.7 * ui_scale))
            name_thick = max(1, int(1.4 * ui_scale))
            count_thick = max(2, int(2.2 * ui_scale))
            section_thick = max(2, int(1.8 * ui_scale))
            total_thick = max(3, int(3 * ui_scale))

            draw_text(
                annotated_frame, "AI TRAFFIC MONITOR",
                (left_x, panel_top + int(39 * ui_scale)),
                title_font, white, title_thick
            )
            draw_text(
                annotated_frame, "VEHICLES INSIDE ROAD ZONE",
                (left_x, panel_top + int(70 * ui_scale)),
                subtitle_font, yellow, subtitle_thick
            )

            header_y = panel_top + int(82 * ui_scale)
            cv2.line(
                annotated_frame, (left_x, header_y),
                (right_x, header_y), divider_color, max(1, int(ui_scale))
            )

            # Four text-only vehicle metrics, replacing logo icons.
            metrics = [
                ("CARS", zone_counts["Car"]),
                ("MOTOS", zone_counts["Motorcycle"]),
                ("BUSES", zone_counts["Bus"]),
                ("TRUCKS", zone_counts["Truck"])
            ]
            col_width = content_width / 4.0
            name_y = panel_top + int(111 * ui_scale)
            count_y = panel_top + int(151 * ui_scale)

            for index, (metric_name, metric_count) in enumerate(metrics):
                center_x = int(left_x + (index + 0.5) * col_width)
                name_width = cv2.getTextSize(
                    metric_name, cv2.FONT_HERSHEY_SIMPLEX,
                    name_font, name_thick
                )[0][0]
                value_width = cv2.getTextSize(
                    str(metric_count), cv2.FONT_HERSHEY_SIMPLEX,
                    count_font, count_thick
                )[0][0]

                draw_text(
                    annotated_frame, metric_name,
                    (center_x - name_width // 2, name_y),
                    name_font, cyan, name_thick
                )
                draw_text(
                    annotated_frame, str(metric_count),
                    (center_x - value_width // 2, count_y),
                    count_font, white, count_thick
                )

                if index:
                    divider_x = int(left_x + index * col_width)
                    cv2.line(
                        annotated_frame,
                        (divider_x, panel_top + int(92 * ui_scale)),
                        (divider_x, panel_top + int(165 * ui_scale)),
                        divider_color, max(1, int(ui_scale))
                    )

            density_divider_y = panel_top + int(176 * ui_scale)
            cv2.line(
                annotated_frame, (left_x, density_divider_y),
                (right_x, density_divider_y),
                divider_color, max(1, int(ui_scale))
            )

            density_y = panel_top + int(207 * ui_scale)
            draw_text(
                annotated_frame, "ROAD ZONE DENSITY",
                (left_x, density_y),
                section_font, white, section_thick
            )

            badge_font = 0.34 * ui_scale
            badge_thick = max(2, int(1.5 * ui_scale))
            badge_text_size = cv2.getTextSize(
                traffic_density, cv2.FONT_HERSHEY_SIMPLEX,
                badge_font, badge_thick
            )[0]
            badge_width = badge_text_size[0] + int(22 * ui_scale)
            badge_height = int(25 * ui_scale)
            badge_x = right_x - badge_width
            badge_y = density_y - int(21 * ui_scale)

            cv2.rectangle(
                annotated_frame, (badge_x, badge_y),
                (right_x, badge_y + badge_height), (0, 210, 255), -1
            )
            draw_text(
                annotated_frame, traffic_density,
                (badge_x + int(11 * ui_scale), badge_y + int(18 * ui_scale)),
                badge_font, (0, 0, 0), badge_thick
            )
            draw_text(
                annotated_frame, f"{zone_vehicle_total} vehicles",
                (left_x, panel_top + int(265 * ui_scale)),
                total_font, yellow, total_thick
            )

            # 17. FPS DISPLAY
            # ==================================================

            draw_text(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (width - int(175 * ui_scale), int(42 * ui_scale)),
                0.58 * ui_scale,
                (0, 235, 255),
                max(2, int(2 * ui_scale))
            )

            # ==================================================
            # 18. SAVE PROCESSED VIDEO
            # ==================================================

            writer.write(annotated_frame)

            # ==================================================
            # 19. DISPLAY VIDEO
            # ==================================================

            new_width = max(
                1,
                int(width * display_scale)
            )

            new_height = max(
                1,
                int(height * display_scale)
            )

            display_frame = cv2.resize(
                annotated_frame,
                (new_width, new_height)
            )

            cv2.imshow(
                "AI Traffic Monitor - Vehicle Tracking",
                display_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    # ======================================================
    # 20. FINAL SUMMARY
    # ======================================================

    print("\n========== TRAFFIC SUMMARY ==========")

    print(f"Processed frames: {processed_frames}")

    print("\nVehicles crossed the counting line:")

    for name, count in crossed_counts.items():
        print(f"{name}: {count}")

    print(
        f"\nTotal vehicles crossed: "
        f"{sum(crossed_counts.values())}"
    )

    print("\nSpeed estimation: Pixels per second")

    print("\nLicense plate readings by vehicle ID:")
    if plate_results_by_track:
        for vehicle_id, reading in sorted(
            plate_results_by_track.items(), key=lambda item: str(item[0])
        ):
            print(
                f"Vehicle ID {vehicle_id}: {reading['text']} "
                f"(confidence: {reading['confidence']:.2f}, "
                f"reads: {reading['read_count']}, "
                f"stable: {reading['stable']})"
            )
    else:
        print("No license plates were successfully read.")

    print("=====================================")

    print(f"\nOutput saved to: {output_path}")
