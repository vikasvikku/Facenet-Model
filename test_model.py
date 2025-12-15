import tensorflow as tf
import numpy as np
import os
import cv2
import time
from scipy.spatial.distance import euclidean  # Used for comparison of embeddings
from mtcnn import MTCNN  # Used for live face detection and alignment
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Lambda # Required for custom_objects

# --- CONFIGURATION ---
MODEL_PATH = "my_facenet_model.h5"  # Your trained model from script 3
ALIGNED_DATA_DIR = "dataset_aligned"
THRESHOLD = 0.85 
IMG_SIZE = (160, 160)
# ---------------------

# Custom L2Normalize layer for model loading
from tensorflow.keras.layers import Layer

class L2Normalize(Layer):
    def __init__(self, axis=1, **kwargs):
        super(L2Normalize, self).__init__(**kwargs)
        self.axis = axis
    
    def call(self, x):
        return tf.nn.l2_normalize(x, axis=self.axis)
    
    def get_config(self):
        config = super(L2Normalize, self).get_config()
        config.update({'axis': self.axis})
        return config

# --- REST OF THE CODE (UNCHANGED LOGIC) ---

def get_aligned_face(detector, frame):
    """Detects and aligns a face from a raw frame using MTCNN."""
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.detect_faces(img_rgb)
    
    if not results:
        return None, None
    detection = max(results, key=lambda x: x['box'][2] * x['box'][3])
    x, y, w, h = detection['box']
    
    margin = int(w * 0.1)
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(frame.shape[1], x + w + margin)
    y2 = min(frame.shape[0], y + h + margin) 
    
    face_crop = frame[y1:y2, x1:x2]
    
    try:
        face_resized = cv2.resize(face_crop, IMG_SIZE)
        return face_resized, (x1, y1, x2, y2)
    except Exception:
        return None, None

def preprocess_face(face_array):
    """Preprocesses a 160x160 face array for the MobileNetV2 input."""
    face_array = face_array.astype('float32')
    face_array = tf.keras.applications.mobilenet_v2.preprocess_input(face_array)
    return np.expand_dims(face_array, axis=0)

def generate_embedding(model, preprocessed_face):
    """Generates the 128-dimensional feature vector."""
    return model.predict(preprocessed_face, verbose=0)[0]

def create_embeddings_database(model):
    """STEP 1: Enroll - Generates and stores mean embeddings for all known people."""
    print("--- STEP 1: ENROLLING KNOWN FACES (Creating Database) ---")
    database = {}
    
    for person_name in os.listdir(ALIGNED_DATA_DIR):
        person_dir = os.path.join(ALIGNED_DATA_DIR, person_name)
        if not os.path.isdir(person_dir): continue
        
        embeddings_list = []
        
        for filename in os.listdir(person_dir):
            if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
                img = cv2.imread(os.path.join(person_dir, filename))
                
                if img is None or img.shape[:2] != IMG_SIZE:
                    continue

                preprocessed = preprocess_face(img)
                embedding = generate_embedding(model, preprocessed)
                embeddings_list.append(embedding)

        if embeddings_list:
            database[person_name] = np.mean(embeddings_list, axis=0)
            print(f"  -> Enrolled {person_name} with {len(embeddings_list)} images.")
        else:
            print(f"  -> Warning: No valid images found for {person_name}.")
    
    return database

def find_match(test_embedding, database):
    """STEP 2: Recognition - Finds the closest match using Euclidean Distance."""
    min_dist = float('inf')
    best_match_name = "Unknown"
    
    for name, mean_embedding in database.items():
        distance = euclidean(test_embedding, mean_embedding) 
        
        if distance < min_dist:
            min_dist = distance
            best_match_name = name
    
    if min_dist < THRESHOLD:
        return best_match_name, min_dist
    else:
        return "Unknown", min_dist

def run_webcam_test(model, database, detector):
    """STEP 3: Live Testing with Webcam."""
    print("\n--- STEP 3: STARTING LIVE RECOGNITION (Press 'q' to quit) ---")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        start_time = time.time()
        
        face_array, bbox = get_aligned_face(detector, frame)
        
        if face_array is not None:
            preprocessed = preprocess_face(face_array)
            test_embedding = generate_embedding(model, preprocessed)
            
            name, distance = find_match(test_embedding, database)
            
            x1, y1, x2, y2 = bbox
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            
            text = f"{name} ({distance:.2f})"
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        end_time = time.time()
        fps = 1 / (end_time - start_time + 1e-6) 
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow('Live Face Recognition (Press Q)', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found.")
        print("Please ensure you have run 3_train_facenet.py successfully.")
    else:
        print("--- LOADING MODEL ---")
        
        try:
            facenet_model = load_model(
                MODEL_PATH,
                custom_objects={'L2Normalize': L2Normalize},
                compile=False
            )
        except Exception as e:
            print(f"FATAL ERROR LOADING MODEL: {e}")
            print("\nGUIDANCE: Failed to load the model. Please verify the structure of your saved .h5 file.")
            exit()
            
        print("--- LOADING SUCCESSFUL ---")
        
        mtcnn_detector = MTCNN()
        known_faces_db = create_embeddings_database(facenet_model)
        
        if known_faces_db:
            run_webcam_test(facenet_model, known_faces_db, mtcnn_detector)
        else:
            print("Recognition database is empty. Check your 'dataset_aligned' directory.")