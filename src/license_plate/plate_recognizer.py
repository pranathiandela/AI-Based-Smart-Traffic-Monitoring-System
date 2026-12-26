
import re
import easyocr
import cv2


class LicensePlateRecognizer:
    def __init__(self, languages=None, use_gpu=True):
        if languages is None:
            languages = ["en"]

        print("Loading EasyOCR...")

        self.reader = easyocr.Reader(
            languages,
            gpu=use_gpu
        )

        print("License plate OCR initialized successfully!")

    def preprocess(self, plate_image):
        """
        Prepare a cropped license plate for OCR.
        """

        if plate_image is None or plate_image.size == 0:
            return None

        gray = cv2.cvtColor(
            plate_image,
            cv2.COLOR_BGR2GRAY
        )

        # Enlarge small plate images.
        enlarged = cv2.resize(
            gray,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        # Improve contrast.
        processed = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        ).apply(enlarged)

        return processed

    def recognize(self, plate_image):
        """
        Read text from a cropped license plate.

        Returns:
            Dictionary containing detected text and confidence.
        """

        processed = self.preprocess(plate_image)

        if processed is None:
            return {
                "text": "",
                "confidence": 0.0
            }

        results = self.reader.readtext(
            processed,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )

        if not results:
            return {
                "text": "",
                "confidence": 0.0
            }

        # Combine detected text regions.
        text_parts = []
        confidence_values = []

        for _, text, confidence in results:
            cleaned = re.sub(
                r"[^A-Z0-9]",
                "",
                text.upper()
            )

            if cleaned:
                text_parts.append(cleaned)
                confidence_values.append(float(confidence))

        final_text = "".join(text_parts)

        average_confidence = (
            sum(confidence_values) / len(confidence_values)
            if confidence_values else 0.0
        )

        return {
            "text": final_text,
            "confidence": average_confidence
        }
