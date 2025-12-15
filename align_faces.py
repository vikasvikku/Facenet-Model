import os
import cv2
from mtcnn import MTCNN
import numpy as np

# --- CONFIG ---
RAW_DIR = "dataset_raw"
ALIGNED_DIR = "dataset_aligned"
IMG_SIZE = (160, 160) # FaceNet standard
# --------------

def align_and_crop(detector, img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = detector.detect_faces(img_rgb)
    
    if not results:
        return None

    # Get largest face
    detection = max(results, key=lambda x: x['box'][2] * x['box'][3])
    x, y, w, h = detection['box']
    
    # 1. Simple Crop (Production pipelines often use affine warping here)
    # Adding a small margin
    margin = int(w * 0.1)
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(img.shape[1], x + w + margin)
    y2 = min(img.shape[0], y + h + margin)
    
    face = img[y1:y2, x1:x2]
    
    # 2. Resize
    try:
        face_resized = cv2.resize(face, IMG_SIZE)
        return face_resized
    except:
        return None

def main():
    if not os.path.exists(RAW_DIR):
        print("Please run 1_capture_data.py first!")
        return

    detector = MTCNN()
    count = 0

    print("--- STARTING ALIGNMENT ---")
    for person_name in os.listdir(RAW_DIR):
        person_raw_path = os.path.join(RAW_DIR, person_name)
        person_align_path = os.path.join(ALIGNED_DIR, person_name)
        
        if not os.path.isdir(person_raw_path): continue
        os.makedirs(person_align_path, exist_ok=True)
        
        for file in os.listdir(person_raw_path):
            if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                img = cv2.imread(os.path.join(person_raw_path, file))
                if img is None: continue

                processed_face = align_and_crop(detector, img)
                
                if processed_face is not None:
                    save_name = os.path.join(person_align_path, file)
                    cv2.imwrite(save_name, processed_face)
                    count += 1
                    print(f"Processed: {file}")

    print(f"\nAlignment Complete. {count} images ready for training.")

if __name__ == "__main__":
    main()