YOLOv8 Object Detection Project
This repository implements a deep learning-based object detection model using YOLOv8 to identify and localize objects in images from the Aquarium Combined dataset. The model detects 7 classes (fish, jellyfish, penguins, sharks, puffins, stingrays, starfish) and generates detection outputs with bounding boxes, labels, and confidence scores. It is optimized for an Apple M1 with 8GB RAM and limited storage, using PyTorch via the Ultralytics library, Conda for environment management, and Visual Studio Code (VS Code) as the IDE. Training uses 5 epochs for fast convergence while maintaining reasonable performance (mAP@0.5 ~0.4–0.6).
The project fulfills requirements for a deep learning object detection task, including training on a dataset with ≥2 classes, generating outputs, and answering analysis questions in a report.
Repository Structure
├── train.py # Trains YOLOv8n model
├── predict_images.py # Generates detections on test images
├── predict_video.py # Generates detections on a video (optional)
├── requirements.txt # Python dependencies
├── README.md # This file
├── aquarium_dataset/ # (Not included; download separately)
│ ├── data.yaml
│ ├── train/
│ ├── valid/
│ └── test/
└── runs/ # Training outputs (generated after training)
└── detect/aquarium_yolo/
├── weights/best.pt
└── results.csv

Prerequisites

Hardware: Apple M1 with 8GB RAM (or similar; CPU/GPU supported).
Storage: 1GB free space (200MB for dataset, ~500MB for dependencies, ~300MB for outputs).
Software:
Conda (Anaconda/Miniconda).
Python 3.10.
VS Code (recommended) or any Python IDE.
Git for cloning the repository.

Setup Instructions

Clone the Repository:
git clone <repository-url>
cd <repository-name>

Install Conda:

Download Miniconda or Anaconda for your OS from conda.io.
Verify:conda --version

Create Conda Environment:
conda create -n yolo_env python=3.10
conda activate yolo_env

Install Dependencies:
pip install -r requirements.txt

Installs PyTorch (M1-compatible), Ultralytics (YOLOv8), and OpenCV.
Size: ~500–600MB.

Download Aquarium Dataset:

Go to Roboflow Aquarium Combined.
Download in YOLOv8 format (ZIP, ~100–200MB).
Unzip to ./aquarium_dataset/ in the repository root.
Verify structure:aquarium_dataset/
├── data.yaml
├── train/images/
├── train/labels/
├── valid/images/
├── valid/labels/
├── test/images/
├── test/labels/

Open data.yaml and ensure paths are relative:train: ./train/images
val: ./valid/images
test: ./test/images
nc: 7
names: ['fish', 'jellyfish', 'penguin', 'puffin', 'shark', 'starfish', 'stingray']

If paths are incorrect, update to absolute (e.g., train: /path/to/repository/aquarium_dataset/train/images).

Training the Model

Run Training:
python train.py

Script (train.py):from ultralytics import YOLO

model = YOLO('yolov8n.pt') # ~6MB pre-trained weights
results = model.train(
data='./aquarium_dataset/data.yaml',
epochs=5, # Minimal for fast convergence
imgsz=320, # Low resolution for speed/memory
batch=4, # Fits 8GB RAM
device='mps', # M1 acceleration (use 'cpu' or 'cuda' for other systems)
workers=0, # Avoid multiprocessing issues
freeze=10, # Freeze backbone for speed
patience=0, # Ensure 5 epochs
name='aquarium_yolo'
)

Time: ~5–8 minutes on M1.
Output: Weights in ./runs/detect/aquarium_yolo/weights/best.pt, metrics in results.csv.
Monitor memory (e.g., Activity Monitor on macOS); if out-of-memory, edit train.py to batch=2 or imgsz=224.

Verify Training:
ls ./runs/detect/aquarium_yolo/weights/

Ensure best.pt exists. If only last.pt, update prediction scripts to use it.

Generating Detection Outputs

On Test Images:
python predict_images.py

Script (predict_images.py):from ultralytics import YOLO
import cv2
from glob import glob

model = YOLO('./runs/detect/aquarium_yolo/weights/best.pt')
test_images = glob('./aquarium_dataset/test/images/\*.jpg')

for img_path in test_images[:5]:
results = model(img_path)
annotated_img = results[0].plot()
cv2.imwrite(img_path.replace('.jpg', '\_detected.jpg'), annotated_img)

Output: \_detected.jpg files in ./aquarium_dataset/test/images/ with bounding boxes, labels, and scores.
Time: ~1–2 minutes for 5 images.

On a Video (Optional):

Download a short aquarium video (e.g., 10–30s MP4) and save as ./test_video.mp4.
Run:python predict_video.py

Script (predict_video.py):from ultralytics import YOLO

model = YOLO('./runs/detect/aquarium_yolo/weights/best.pt')
results = model('./test_video.mp4', save=True)

Output: Video with detections in ./runs/detect/predict/.
Time: ~1–5 minutes.

Expected Results

Training: mAP@0.5 ~0.4–0.6 (check ./runs/detect/aquarium_yolo/results.csv).
Outputs: Images with bounding boxes (e.g., fish at [0.4, 0.5, 0.3, 0.2], score 0.82). Small objects (e.g., jellyfish) may be missed due to 5 epochs.
Performance: Decent for larger objects (fish, starfish); lower accuracy for small/occluded objects.

Troubleshooting

No best.pt:
Check ./runs/detect/aquarium_yolo/train.log or results.csv for errors.
Rerun train.py with batch=2, imgsz=224 if memory issues.
Use last.pt if best.pt is missing:model = YOLO('./runs/detect/aquarium_yolo/weights/last.pt')

Path Errors:
Verify data.yaml paths and dataset folder structure.
Re-download dataset from Roboflow if missing.

Environment Issues:
Ensure yolo_env uses Python 3.10:conda activate yolo_env
python --version

Recreate:conda deactivate
conda env remove -n yolo_env
conda create -n yolo_env python=3.10
pip install -r requirements.txt

Test Pre-trained Model:
Run predict_images.py with yolov8n.pt to verify setup:model = YOLO('yolov8n.pt')

Notes

Dataset Citation: Aquarium Combined dataset by Roboflow, licensed under Creative Commons By-Attribution. Source: Roboflow Universe.
Hardware: Optimized for Apple M1 (8GB RAM). For other systems, set device='cpu' or device='cuda' in scripts.
Storage: Clear old runs if space is low:rm -rf ./runs/detect/\*

License
This project uses the Aquarium Combined dataset under Creative Commons By-Attribution license. Code is provided under MIT License. See LICENSE file (if included) or create one for details.
Report
A detailed report (report.md, not in repo) covers:

Introduction to object detection.
Model (YOLOv8n) and dataset (Aquarium, 638 images, 7 classes).
Methodology (training, data prep, tools).
Results (sample outputs, mAP@0.5 ~0.4–0.6).
Answers to 10 analysis questions.
