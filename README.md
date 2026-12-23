# AI-Powered Intruder Tracking System

An intelligent, real-time security and intruder tracking system combining **YOLOv8, FaceNet, OpenCV, and Arduino** to detect, track, and recognize individuals while integrating physical sensors and automated evidence logging.

## Overview

Traditional CCTV systems continuously record video without understanding what is happening. This project introduces an AI-powered security system that detects people, recognizes registered individuals, tracks suspicious activity, and collects evidence of potential intruders.

The system combines computer vision and embedded hardware to provide intelligent monitoring with motion-based power-saving capabilities.

## Key Features

- **Real-Time Person Detection:** Uses YOLOv8n to detect and track people through a live camera feed.
- **Face Recognition:** Uses MTCNN for face detection and FaceNet for facial feature extraction and recognition.
- **Known Person Identification:** Recognizes registered individuals using previously generated facial embeddings.
- **Intruder Detection:** Classifies unrecognized faces as potential intruders.
- **Temporal Suspicion Tracking:** Maintains suspicion probabilities for tracked individuals instead of making decisions from a single frame.
- **Arduino Integration:** Communicates with Arduino over USB serial.
- **Motion-Based Sleep Mode:** Uses a PIR sensor to pause intensive AI processing when no motion is detected.
- **Distance Measurement:** Integrates an ultrasonic sensor to display distance measurements.
- **Evidence Logging:** Automatically captures images of potential intruders and records timestamps, tracking IDs, and distances in a CSV file.
- **Desktop GUI:** Provides a user-friendly interface for dataset collection, embedding generation, and launching the tracker.

## System Architecture

The system is divided into two major components:

### 1. AI Processing Unit (Python)

The computer handles the computationally intensive tasks:

- YOLOv8 for person detection and multi-object tracking.
- MTCNN for face detection.
- FaceNet (InceptionResnetV1) for facial embedding generation.
- PyTorch for deep learning inference.
- OpenCV for camera handling and image processing.

### 2. Hardware Control Unit (Arduino)

The Arduino handles sensor communication and physical hardware integration:

- PIR motion sensor for detecting movement.
- Ultrasonic sensor for measuring distance.
- MG996R servo motors for the pan-tilt tracking mechanism.
- USB serial communication with the Python application.

### Processing Workflow

1. The PIR sensor detects motion.
2. The Arduino communicates sensor readings to the Python application.
3. YOLOv8 detects and tracks people in the camera feed.
4. MTCNN detects faces within person regions.
5. FaceNet generates facial embeddings.
6. The generated embeddings are compared with registered facial embeddings.
7. The system updates the person's recognition status and suspicion probability.
8. Potential intruders trigger evidence capture and CSV logging.
9. Tracking coordinates are transmitted to Arduino.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Person Detection | YOLOv8 |
| Face Detection | MTCNN |
| Face Recognition | FaceNet (InceptionResnetV1) |
| Computer Vision | OpenCV |
| Numerical Processing | NumPy |
| Model Evaluation | Scikit-learn |
| Desktop GUI | CustomTkinter |
| Hardware | Arduino Uno |
| Communication | PySerial |
| Data Logging | CSV |

## Hardware Requirements

| Component | Purpose |
|---|---|
| Computer/Laptop | AI model execution |
| USB Camera/Webcam | Live video input |
| Arduino Uno | Hardware control |
| PIR Motion Sensor | Motion detection |
| Ultrasonic Sensor | Distance measurement |
| MG996R Servo Motors | Pan-tilt tracking mechanism |
| External Power Supply | Servo power, as required |

## Project Structure

```text
intruder_system/
│
├── main.py
├── gui.py
├── create_dataset.py
├── train_faces.py
├── eval.py
│
├── intruder_arduino/
│   └── intruder_arduino.ino
│
├── dataset/                 # Created locally
├── intruder_logs/           # Generated locally
│
├── embeddings.pt            # Generated locally
├── yolov8n.pt               # Downloaded automatically
│
├── requirements.txt
├── README.md
├── .gitignore
│
└── Intruder_System_Presentation.pptx
```

## Installation and Setup

### Prerequisites

- Windows 10/11
- Python 3.10
- Anaconda or Miniconda
- Git
- NVIDIA GPU (recommended, optional)
- Arduino IDE

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Intruder-Detection-System.git

cd Intruder-Detection-System
```

### 2. Create Conda Environment

```bash
conda create -n intruder-env python=3.10 -y

conda activate intruder-env
```

### 3. Install PyTorch

For NVIDIA GPU acceleration, install a compatible CUDA-enabled PyTorch build.

Example:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
```

For CPU-only execution, use the appropriate CPU installation from the official PyTorch installation guide.

### 4. Install Project Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Connect Arduino

- Upload the Arduino sketch from `intruder_arduino/intruder_arduino.ino`.
- Connect Arduino to the computer through USB.
- Configure the correct serial port in `main.py` (default: `COM3`).
- Ensure the baud rate matches on both sides (default: `9600`).

## Running the Project

Launch the desktop application:

```bash
python gui.py
```

The GUI provides three main operations:

### 1. Capture Dataset

- Enter the person's name.
- Click **Capture Dataset**.
- The system captures up to 100 face images.
- Images are stored in a separate directory under `dataset/`.

### 2. Generate Face Embeddings

- Click **Generate Embeddings (Train)**.
- The system processes registered face images.
- FaceNet generates facial embeddings.
- The generated embeddings and corresponding labels are saved in `embeddings.pt`.

### 3. Run Intruder Tracker

- Click **Run Intruder Tracker**.
- The camera feed starts.
- YOLOv8 detects and tracks people.
- FaceNet attempts to recognize registered individuals.
- Potential intruders are tracked and logged automatically.

Press **ESC** to exit the tracking window.

## Evidence Collection and Logging

The system maintains an `intruder_logs/` directory.

It automatically generates:

- Captured images of potential intruders.
- `intruder_log.csv` containing:
  - Date and time
  - Tracking ID
  - Measured distance (cm)
  - Captured image path

A five-second logging cooldown is implemented for each tracking ID to reduce duplicate evidence.

## Model Evaluation

The `eval.py` script evaluates face recognition using the registered dataset.

Evaluation metrics include:

- Accuracy
- Weighted Precision
- Weighted Recall
- Confusion Matrix
- Per-class Accuracy

Run:

```bash
python eval.py
```

Ensure the dataset and generated `embeddings.pt` are available before evaluation.

## Configuration

Some important configuration values can be adjusted in the Python source files:

| Parameter | Default |
|---|---|
| Camera index | 0 |
| Arduino port | COM3 |
| Serial baud rate | 9600 |
| Face dataset images | Up to 100 per person |
| Face matching distance threshold | 0.8 |
| Sleep mode timeout | 10 seconds |
| Intruder logging cooldown | 5 seconds |
| Camera resolution | 640 × 480 |

## Future Improvements

- Cloud-based security notifications.
- Night-vision camera integration.
- Improved face recognition under different lighting conditions.
- Deployment on Raspberry Pi 5 or other edge devices.
- Remote monitoring dashboard.
- Improved recognition and false-positive handling.

## Important Notes

- This project is an academic prototype and should not be treated as a standalone production security system.
- Face recognition can produce false positives and false negatives.
- Register individuals only with their informed consent.
- Keep facial datasets, generated embeddings, and captured security footage private.
- GPU acceleration is optional; CPU execution is also supported, although performance may be lower.

## Author

**AI-Powered Intruder Tracking System**

Developed as an academic project integrating Artificial Intelligence, Computer Vision, and Embedded Systems.

---

*If you find this project interesting, feel free to explore the source code and contribute improvements.*