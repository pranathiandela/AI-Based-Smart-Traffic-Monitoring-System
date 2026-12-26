
# AI-Based Smart Traffic Monitoring System

An AI-powered traffic monitoring and analytics system that uses computer vision and deep learning to detect, track, count, and analyze vehicles in traffic video footage.

## Features

- **Vehicle Detection:** Detects cars, motorcycles, buses, and trucks using YOLOv8.
- **Vehicle Tracking:** Uses ByteTrack to maintain consistent vehicle IDs across video frames.
- **Vehicle Counting:** Counts unique tracked vehicles by category.
- **Traffic Density Analysis:** Monitors a defined road region and classifies traffic density as LOW, MEDIUM, or HIGH.
- **Speed Estimation:** Estimates vehicle movement in pixels per second.
- **License Plate Detection:** Detects license plate regions using a custom YOLO model.
- **License Plate Recognition:** Uses EasyOCR to extract text from detected plate regions.
- **Video Processing:** Processes traffic footage and generates annotated output videos.

## Application Screenshots

### Vehicle Detection and Tracking

The system detects and tracks vehicles using YOLOv8 and ByteTrack, displaying vehicle IDs, classifications, and estimated movement speeds.

![Vehicle Detection and Tracking](assets/screenshots/traffic-monitor-overview.png)

### Traffic Density Monitoring

The road-zone monitoring module counts vehicles within a defined region and classifies traffic density as LOW, MEDIUM, or HIGH.

![Traffic Density Analysis](assets/screenshots/traffic-density-analysis.png)



## System Architecture

The system processes traffic video through vehicle detection, tracking, traffic analysis, and license plate recognition modules.

```mermaid
flowchart TD
    A["Input Video / Webcam"] --> B["main.py"]
    B --> C["vehicle_detector.py"]

    C --> D["OpenCV Frame Processing"]
    D --> E["YOLOv8 Vehicle Detection"]
    E --> F["ByteTrack Vehicle Tracking"]

    F --> G["Vehicle Analysis"]
    G --> H["Vehicle Counting"]
    G --> I["Traffic Density Analysis"]
    G --> J["Speed Estimation"]

    F --> K["License Plate Detection"]
    K --> L["Plate Detector - YOLO"]
    L --> M["Plate Crop"]
    M --> N["EasyOCR Recognition"]
    N --> O["PlateReadingAggregator"]
    O --> P["Vehicle ID Association"]

    H --> Q["Annotated Output Video"]
    I --> Q
    J --> Q
    P --> Q
    Q --> R["OpenCV Video Writer"]
```

### Main Modules

| Module | Responsibility |
|---|---|
| `main.py` | Application entry point and argument parsing |
| `vehicle_detector.py` | Main video processing and analysis pipeline |
| `vehicle_tracker.py` | YOLOv8 vehicle detection and ByteTrack tracking |
| `plate_detector.py` | License plate detection |
| `plate_recognizer.py` | License plate text recognition using EasyOCR |
| `utils.py` | Plate text processing and reading aggregation |


## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Vehicle Detection | YOLOv8 |
| Object Tracking | ByteTrack |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| License Plate Detection | YOLO |
| OCR | EasyOCR |
| Numerical Processing | NumPy |

## Project Structure

```text
AI-Based-Smart-Traffic-Monitoring-System/
|-- assets/
|   |-- screenshots/
|       |-- traffic-monitor-overview.png
|       |-- traffic-density-analysis.png
|-- data/
|   |-- raw/
|   |-- processed/
|-- models/
|   |-- weights/
|       |-- yolov8n.pt
|       |-- license_plate_detector.pt
|-- outputs/
|   |-- images/
|   |-- videos/
|-- src/
|   |-- detection/
|   |   |-- vehicle_detector.py
|   |-- tracking/
|   |   |-- vehicle_tracker.py
|   |-- license_plate/
|   |   |-- plate_detector.py
|   |   |-- plate_recognizer.py
|   |   |-- utils.py
|   |-- main.py
|-- tests/
|   |-- test_license_plate.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/pranathiandela/AI-Based-Smart-Traffic-Monitoring-System.git
cd AI-Based-Smart-Traffic-Monitoring-System
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\Activate.ps1
```

Activate it on Linux/macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install PyTorch and TorchVision

Install compatible PyTorch and TorchVision builds for your operating system and available hardware.

For NVIDIA GPU acceleration, follow the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

CPU execution is also supported by the application.

### 5. Add Model Weights

Place the required model files inside:

```text
models/weights/
```

Required files:

- `yolov8n.pt`
- `license_plate_detector.pt`

The license plate model is a project-specific trained weight.

### 6. Add Input Video

Place your traffic video inside:

```text
data/raw/
```

The default input is:

```text
data/raw/traffic.mp4
```

## Run the Application

From the project root:

```bash
python src/main.py
```

To specify a different output video:

```bash
python src/main.py --output outputs/videos/traffic_output.mp4
```

## License Plate Testing

Run the standalone license plate testing utility:

```bash
python tests/test_license_plate.py
```

To test another video:

```bash
python tests/test_license_plate.py data/raw/your_video.mp4
```

Press `Q` to stop the test window.

## Important Notes and Limitations

- Traffic density monitoring uses a road-zone polygon calibrated for the supplied traffic video. It must be adjusted for videos with different camera angles or resolutions.
- Speed estimation currently reports pixels per second. It is not calibrated to real-world kilometres per hour.
- License plate recognition is experimental. OCR output can contain incorrect characters because of image quality, lighting, motion blur, and plate visibility.
- A stable OCR reading means repeated readings agree; it does not guarantee that the registration number is correct.
- Traffic counts and detection performance depend on camera position, video quality, and model predictions.
- This project is a computer vision prototype for traffic monitoring and analytics, not a certified traffic enforcement system.

## Future Improvements

- Real-world speed calibration using camera geometry.
- Improved license plate recognition and validation.
- Support for multiple camera views.
- Traffic analytics dashboard and historical reports.
- Automated evaluation using labelled datasets.

## Project Goal

The goal is to explore how computer vision, deep learning, and object tracking can be combined to build an intelligent traffic monitoring system that extracts useful traffic information from video footage.

---

**Developed as an AI and Computer Vision project.**
