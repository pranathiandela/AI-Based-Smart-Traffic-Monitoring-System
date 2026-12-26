
import re
from difflib import SequenceMatcher


def clean_plate_text(text):
    """Remove unwanted characters from recognized plate text."""

    if not text:
        return ""

    text = text.upper()
    return re.sub(r"[^A-Z0-9]", "", text)


def is_valid_indian_plate(text):
    """Check common Indian vehicle registration formats."""

    text = clean_plate_text(text)

    pattern = r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{1,4}$"

    return bool(re.fullmatch(pattern, text))


def format_plate_result(ocr_result):
    """Prepare OCR output for displaying or storing."""

    text = clean_plate_text(ocr_result.get("text", ""))

    confidence = float(ocr_result.get("confidence", 0.0))
    confidence = max(0.0, min(1.0, confidence))

    return {
        "text": text,
        "confidence": round(confidence, 3),
        "valid_format": is_valid_indian_plate(text)
    }


class PlateReadingAggregator:
    """
    Combines repeated OCR readings belonging to the same vehicle.

    Readings are grouped using text similarity and confidence.
    A result is marked stable only after enough matching readings.
    """

    def __init__(self, similarity_threshold=0.82, min_readings=2):

        self.similarity_threshold = similarity_threshold
        self.min_readings = min_readings

        # Each vehicle tracking ID has its own OCR history.
        self.vehicle_readings = {}

    def add_reading(self, track_id, ocr_result):

        result = format_plate_result(ocr_result)

        if not result["text"]:
            return self.get_best_reading(track_id)

        if result["confidence"] <= 0:
            return self.get_best_reading(track_id)

        track_id = str(track_id)

        if track_id not in self.vehicle_readings:
            self.vehicle_readings[track_id] = []

        self.vehicle_readings[track_id].append(result)

        return self.get_best_reading(track_id)

    def get_best_reading(self, track_id):

        track_id = str(track_id)

        readings = self.vehicle_readings.get(track_id, [])

        if not readings:
            return {
                "text": "",
                "confidence": 0.0,
                "valid_format": False,
                "read_count": 0,
                "stable": False
            }

        # Build possible similarity groups.
        best_group = []
        best_score = -1

        for candidate in readings:

            group = []

            for reading in readings:

                similarity = SequenceMatcher(
                    None,
                    candidate["text"],
                    reading["text"]
                ).ratio()

                if similarity >= self.similarity_threshold:
                    group.append(reading)

            group_score = sum(
                item["confidence"] for item in group
            )

            if (
                group_score > best_score
                or (
                    group_score == best_score
                    and len(group) > len(best_group)
                )
            ):
                best_score = group_score
                best_group = group

        # Choose the most representative reading in the group.
        representative = max(
            best_group,
            key=lambda item: (
                sum(
                    SequenceMatcher(
                        None,
                        item["text"],
                        other["text"]
                    ).ratio()
                    for other in best_group
                ),
                item["confidence"]
            )
        )

        average_confidence = sum(
            item["confidence"] for item in best_group
        ) / len(best_group)

        return {
            "text": representative["text"],
            "confidence": round(average_confidence, 3),
            "valid_format": is_valid_indian_plate(
                representative["text"]
            ),
            "read_count": len(best_group),
            "stable": len(best_group) >= self.min_readings
        }

    def clear_track(self, track_id):
        """Remove OCR history for one vehicle."""

        self.vehicle_readings.pop(str(track_id), None)

    def clear_all(self):
        """Remove all stored OCR histories."""

        self.vehicle_readings.clear()
