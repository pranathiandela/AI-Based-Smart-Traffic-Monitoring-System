
from pathlib import Path

import cv2
from ultralytics import YOLO


class LicensePlateDetector:
    def __init__(
        self,
        model_path="models/weights/license_plate_detector.pt",
        confidence=0.35
    ):
        self.model_path = Path(model_path)
        self.confidence = confidence

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"License plate model not found: {self.model_path}"
            )

        self.model = YOLO(str(self.model_path))

        print("License plate detector initialized successfully!")

    def detect(self, frame):
        """
        Detect license plates in a video frame.

        Returns:
            annotated_frame: Frame with detected plate boxes.
            plates: List of detected plate information.
        """

        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            verbose=False
        )

        annotated_frame = frame.copy()
        plates = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                confidence = float(box.conf[0])

                # Keep coordinates inside the frame.
                height, width = frame.shape[:2]

                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))

                if x2 <= x1 or y2 <= y1:
                    continue

                plate_crop = frame[y1:y2, x1:x2].copy()

                if plate_crop.size == 0:
                    continue

                plates.append({
                    "bbox": (x1, y1, x2, y2),
                    "confidence": confidence,
                    "crop": plate_crop
                })

                # Draw the detected plate.
                cv2.rectangle(
                    annotated_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 255),
                    2
                )

                label = f"License Plate {confidence:.2f}"

                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )

        return annotated_frame, plates
