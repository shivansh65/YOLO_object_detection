from ultralytics import YOLO

model = YOLO('yolov8n.pt')  # ~6MB pre-trained weights
results = model.train(
    data='/Users/shivanshsharma/Desktop/XYZ/aquarium_dataset/data.yaml',  # Verify path
    epochs=5,      # Minimum for decent learning
    imgsz=320,     # Low resolution for speed and memory
    batch=4,       # Small batch for 8GB RAM
    device='mps',  # M1 acceleration
    workers=0,     # Avoid multiprocessing issues
    freeze=10,     # Freeze first 10 layers (backbone) for faster training
    patience=0,    # Disable early stopping to ensure 5 epochs
    name='aquarium_yolo'  # Output folder
)