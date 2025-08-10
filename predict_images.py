from ultralytics import YOLO
import cv2
from glob import glob


model = YOLO('/Users/shivanshsharma/Desktop/XYZ/runs/detect/aquarium_yolo/weights/last.pt')
test_images = glob('/Users/shivanshsharma/Desktop/XYZ/aquarium_dataset/test/images/*.jpg')

for img_path in test_images[:5]:
    results = model(img_path)
    annotated_img = results[0].plot()
    cv2.imwrite(img_path.replace('.jpg', '_detected.jpg'), annotated_img)