# Computer Vision Project

A Python computer vision project for image preprocessing, image classification, and vehicle detection and tracking. The project uses OpenCV, TensorFlow/Keras, YOLO11, and ByteTrack.

The output video is accessible here: https://youtu.be/r4n9Cn-t4t4

## Features

- Image resizing, cropping, color conversion, grayscale conversion, normalization, and Gaussian blur
- Image classification using transfer learning with MobileNetV2
- Vehicle detection with YOLO11
- Multi-object vehicle tracking with ByteTrack
- Export of processed images and tracked video results

## Project Structure

```text
.
├── Dataset/              # Classification dataset organized by class folders
├── images/               # Input images for preprocessing
├── video_sequences/      # Input JPG frames for vehicle tracking
├── outputs/              # Generated preprocessing results
├── preprocessing.py      # OpenCV image preprocessing examples
├── classification.py     # MobileNetV2 classification training script
├── detection_tracking.py # YOLO11 vehicle detection and ByteTrack tracking
├── bytetrack.yaml        # ByteTrack configuration
├── yolo11n.pt            # YOLO11 model weights
├── requirements.txt      # Python dependencies
└── classifier.keras      # Saved classification model
```

## Requirements

- Python 3.9 or newer
- OpenCV
- TensorFlow
- Ultralytics
- NumPy
- Matplotlib
- Pillow

## Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/emiryucedag/computer-vision.git
cd computer-vision
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Image Preprocessing

Make sure an image exists at `images/sample.jpg`, then run:

```bash
python preprocessing.py
```

The script displays the intermediate results and saves processed images to the `outputs/` directory.

### Image Classification

Organize the classification dataset into class-specific folders:

```text
Dataset/
├── class_1/
│   ├── image_01.jpg
│   └── image_02.jpg
└── class_2/
    ├── image_03.jpg
    └── image_04.jpg
```

Start training with:

```bash
python classification.py
```

The script creates training and validation sets, trains a frozen MobileNetV2-based classifier for 10 epochs, evaluates it, and saves the model as `classifier.keras`.

### Vehicle Detection and Tracking

Place sequential JPG frames in `video_sequences/` and make sure `yolo11n.pt` and `bytetrack.yaml` are available in the project directory. Run:

```bash
python detection_tracking.py
```

The processed frames are combined into `vehicle_tracking.mp4`. The script tracks cars, motorcycles, buses, and trucks and writes each detected object's class, tracking ID, and confidence score onto the output video.

## Notes

- The generated `vehicle_tracking.mp4` file is ignored because GitHub rejects files larger than 100 MB.
- Large videos and datasets should be stored outside the repository or managed with Git LFS.
- The classification script expects images to be arranged in folders by class.

## Technologies

- Python
- OpenCV
- NumPy
- Matplotlib
- TensorFlow/Keras
- MobileNetV2
- Ultralytics YOLO11
- ByteTrack
