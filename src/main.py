import argparse

from detection.vehicle_detector import run_detection


def main():
    parser = argparse.ArgumentParser(
        description="AI Traffic Monitor - Vehicle Detection"
    )

    parser.add_argument(
        "--source",
        default="data/raw/traffic.mp4",
        help="Input video path, or 0 for webcam"
    )

    parser.add_argument(
        "--output",
        default="outputs/videos/traffic_detected.mp4",
        help="Output video path"
    )

    args = parser.parse_args()

    run_detection(
        video_source=args.source,
        output_path=args.output
    )


if __name__ == "__main__":
    main()