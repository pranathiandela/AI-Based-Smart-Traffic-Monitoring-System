
from pathlib import Path
import sys
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.license_plate.plate_detector import LicensePlateDetector
from src.license_plate.plate_recognizer import LicensePlateRecognizer
from src.license_plate.utils import format_plate_result


MODEL_PATH = ROOT / "models" / "weights" / "license_plate_detector.pt"

# Use the video supplied in the command.
# Default to the original traffic video if none is supplied.
VIDEO_PATH = (
    (ROOT / sys.argv[1]).resolve()
    if len(sys.argv) > 1
    else ROOT / "data" / "raw" / "traffic.mp4"
)


def main():

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    print(f"\nTesting video: {VIDEO_PATH.name}")

    print("\nInitializing license plate detector...")
    detector = LicensePlateDetector(
        model_path=str(MODEL_PATH),
        confidence=0.35
    )

    print("\nInitializing OCR recognizer...")
    recognizer = LicensePlateRecognizer(
        languages=["en"],
        use_gpu=True
    )

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open video.")

    frame_number = 0
    detected_plates = set()

    print("\nALPR test started!")
    print("Press Q to stop.\n")

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1
        display_frame = frame.copy()

        # Process every fifth frame.
        if frame_number % 5 == 0:

            display_frame, plates = detector.detect(frame)

            for plate in plates:

                crop = plate["crop"]

                ocr_result = recognizer.recognize(crop)
                result = format_plate_result(ocr_result)

                plate_text = result["text"]
                confidence = result["confidence"]

                if plate_text:
                    detected_plates.add(plate_text)

                x1, y1, x2, y2 = plate["bbox"]

                label = (
                    f"{plate_text} ({confidence:.2f})"
                    if plate_text
                    else "Unreadable plate"
                )

                cv2.rectangle(
                    display_frame,
                    (x1, max(0, y1 - 35)),
                    (min(x1 + 300, frame.shape[1]), y1),
                    (0, 0, 0),
                    -1
                )

                cv2.putText(
                    display_frame,
                    label,
                    (x1 + 5, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

                if plate_text:
                    print(
                        f"Frame {frame_number}: "
                        f"{plate_text} | "
                        f"Confidence: {confidence:.2f} | "
                        f"Valid format: {result['valid_format']}"
                    )

        # Resize for display.
        height, width = display_frame.shape[:2]

        display_width = 1100
        display_height = int(height * display_width / width)

        resized = cv2.resize(
            display_frame,
            (display_width, display_height)
        )

        cv2.imshow(
            "AI Traffic Monitor - ALPR Test",
            resized
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\n========== ALPR TEST SUMMARY ==========")
    print(f"Video: {VIDEO_PATH.name}")
    print(f"Frames processed: {frame_number}")
    print(f"Unique plate readings: {len(detected_plates)}")

    for plate in sorted(detected_plates):
        print(f"  {plate}")

    print("=======================================")


if __name__ == "__main__":
    main()
