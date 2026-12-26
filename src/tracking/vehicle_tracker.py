import torch
import torch._dynamo.utils
import torchvision

from ultralytics import YOLO


VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}


class VehicleTracker:

    def __init__(
        self,
        model_path,
        confidence=0.35,
        device=None
    ):
        self.confidence = confidence

        if device is None:
            device = 0 if torch.cuda.is_available() else "cpu"

        self.device = device

        print("Loading shared vehicle tracking engine...")

        self.model = YOLO(str(model_path))

        print("Shared YOLO + ByteTrack engine initialized!")

    def track(self, frame):

        result = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES.keys()),
            conf=self.confidence,
            device=self.device,
            verbose=False
        )[0]

        return result