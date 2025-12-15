import tensorflow as tf
import os
import numpy as np
import random
import matplotlib.pyplot as plt
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Lambda, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence

# --- CONFIGURATION ---
DATA_DIR = "dataset_aligned"
BATCH_SIZE = 16 
EMBEDDING_DIM = 128 # The standard FaceNet output size
EPOCHS = 30         # Increased epochs for better fine-tuning
ALPHA = 0.2         # Triplet margin
IMG_WIDTH, IMG_HEIGHT = 160, 160
# ---------------------

def get_triplets(dataset_path):
    """
    Generates a continuous stream of (Anchor, Positive, Negative) image paths.
    """
    people = {}
    
    # Map person names to image paths
    for person in os.listdir(dataset_path):
        folder = os.path.join(dataset_path, person)
        if os.path.isdir(folder):
            imgs = [os.path.join(folder, f) for f in os.listdir(folder) 
                     if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            # Must have more than one image to form an Anchor-Positive pair
            if len(imgs) > 1:
                people[person] = imgs
    
    if len(people) < 2:
        raise ValueError("Training requires at least 2 people with multiple images each.")
    
    all_people = list(people.keys())
    
    # Function to load and preprocess a single image
    def load_img(path):
        img = tf.keras.utils.load_img(path, target_size=(IMG_WIDTH, IMG_HEIGHT))
        img = tf.keras.utils.img_to_array(img)
        # Use MobileNetV2 preprocessing (rescales pixel values to [-1, 1])
        img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
        return img
    
    # Infinite loop to yield triplets
    while True:
        # 1. Choose Anchor Person
        anchor_person = random.choice(all_people)
        
        # 2. Choose Anchor & Positive (Same Person)
        a_path, p_path = random.sample(people[anchor_person], 2)
        
        # 3. Choose Negative Person (Different Person)
        negative_person = random.choice([p for p in all_people if p != anchor_person])
        n_path = random.choice(people[negative_person])
        
        # 4. Yield Preprocessed Tensors
        yield (load_img(a_path), load_img(p_path), load_img(n_path))

class TripletSequence(Sequence):
    """
    Keras Sequence for feeding triplets to the model's fit method.
    """
    def __init__(self, batch_size, steps_per_epoch):
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch
        # Initialize the generator (may raise ValueError if data is insufficient)
        self.triplet_gen = get_triplets(DATA_DIR) 
        
    def __len__(self):
        """Returns the number of batches in the epoch."""
        return self.steps_per_epoch
    
    def __getitem__(self, idx):
        """Generates one batch of data."""
        anchors, positives, negatives = [], [], []
        
        for _ in range(self.batch_size):
            a, p, n = next(self.triplet_gen)
            anchors.append(a)
            positives.append(p)
            negatives.append(n)
            
        # FIX: The input list must be converted to a tuple of arrays for Keras
        X_batch = (np.array(anchors), np.array(positives), np.array(negatives))
        # Y is all zeros because the loss is calculated internally from the concatenated outputs
        Y_batch = np.zeros(self.batch_size) 
        
        return X_batch, Y_batch

def triplet_loss(alpha):
    """
    Custom loss function: L = max(0, d(A, P) - d(A, N) + alpha)
    """
    def loss(y_true, y_pred):
        # y_pred contains the concatenated embeddings [Anchor, Positive, Negative]
        total_length = tf.shape(y_pred)[1]
        step = total_length // 3
        
        anchor = y_pred[:, 0:step]
        positive = y_pred[:, step:2*step]
        negative = y_pred[:, 2*step:]
        
        # Calculate squared Euclidean distances
        pos_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        neg_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)
        
        # The core triplet loss calculation
        basic_loss = pos_dist - neg_dist + alpha
        return tf.reduce_mean(tf.maximum(basic_loss, 0.0))
    return loss

def build_model():
    """
    Builds the MobileNetV2-based embedding model and the Triplet training wrapper.
    """
    # 1. Base Embedding Model
    # Using MobileNetV2 due to its efficiency for embedded platforms like RZ/V2L
    base_model = MobileNetV2(input_shape=(IMG_WIDTH, IMG_HEIGHT, 3), 
                             include_top=False, 
                             weights='imagenet')
                             
    base_model.trainable = False # Freeze base layers initially
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(EMBEDDING_DIM)(x)
    # L2 Normalization for DRP-AI compatibility using standard layers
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
    
    embeddings = L2Normalize(axis=1, name='l2_normalize')(x)
    
    embedding_model = Model(base_model.input, embeddings, name="embedding_model")
    
    # 2. Triplet Siamese Training Wrapper
    # This wrapper model is only used for the 'fit' function
    input_anchor = Input(shape=(IMG_WIDTH, IMG_HEIGHT, 3), name="input_anchor")
    input_positive = Input(shape=(IMG_WIDTH, IMG_HEIGHT, 3), name="input_positive")
    input_negative = Input(shape=(IMG_WIDTH, IMG_HEIGHT, 3), name="input_negative")
    
    emb_a = embedding_model(input_anchor)
    emb_p = embedding_model(input_positive)
    emb_n = embedding_model(input_negative)
    
    # Concatenate the three embeddings for the Triplet Loss function to slice and calculate distance
    concatenated = tf.keras.layers.Concatenate(axis=1, name='triplet_output')([emb_a, emb_p, emb_n])
    
    train_model = Model(inputs=[input_anchor, input_positive, input_negative], outputs=concatenated)
    
    return embedding_model, train_model

def main():
    # --- Robust Initial Checks ---
    if not os.path.exists(DATA_DIR):
        print(f"Error: Aligned dataset directory '{DATA_DIR}' not found.")
        print("Please ensure you have run 1_capture_data.py and 2_align_faces.py successfully.")
        return
    
    try:
        # Check people count inside the generator logic (handles empty folders, too)
        test_gen = get_triplets(DATA_DIR)
        next(test_gen) # Test if the generator can yield at least one batch
    except ValueError as e:
        print(f"Configuration Error: {e}")
        return
    except StopIteration:
        print("Configuration Error: Triplet generator failed to yield data.")
        return
        
    print("--- BUILDING MODEL ---")
    embedding_model, train_model = build_model()
    
    # We use a relatively low learning rate for fine-tuning
    train_model.compile(optimizer=Adam(learning_rate=0.0001), loss=triplet_loss(ALPHA))
    
    print("--- STARTING TRAINING ---")
    # 50 batches * 16 images/batch = 800 triplets per epoch (sufficient for fine-tuning)
    steps_per_epoch = 50 
    
    # Instantiate the corrected sequence generator
    train_sequence = TripletSequence(BATCH_SIZE, steps_per_epoch)
    
    print(f"Training for {EPOCHS} epochs, {steps_per_epoch} steps/epoch...")
    
    history = train_model.fit(
        train_sequence,
        epochs=EPOCHS
    )
    
    print("\n--- SAVING INFERENCE MODEL ---")
    # Save in multiple formats for DRP-AI compatibility
    embedding_model.save("my_facenet_model.h5")
    print("Model saved as 'my_facenet_model.h5'.")
    
    # Save as SavedModel format for ONNX conversion
    try:
        embedding_model.save("facenet_savedmodel", save_format='tf')
        print("Model exported as SavedModel format in 'facenet_savedmodel/' directory.")
    except Exception as e:
        print(f"SavedModel export failed: {e}")
        print("Using .h5 model for ONNX conversion instead.")
    
    print("\nNEXT STEPS for DRP-AI:")
    print("1. Convert model to ONNX using convert_to_onnx.py")
    print("2. Use DRP-AI Translator to convert ONNX to DRP-AI format")
    print("3. Deploy to RZ/V2L board")

if __name__ == "__main__":
    main()