import tensorflow as tf
import os
import numpy as np
import random
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Lambda, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# --- CONFIG ---
DATA_DIR = "dataset_aligned"
BATCH_SIZE = 8
EMBEDDING_DIM = 128
EPOCHS = 10
ALPHA = 0.2

def load_all_data():
    people = {}
    for person in os.listdir(DATA_DIR):
        folder = os.path.join(DATA_DIR, person)
        if os.path.isdir(folder):
            imgs = []
            for f in os.listdir(folder):
                if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                    img_path = os.path.join(folder, f)
                    img = tf.keras.utils.load_img(img_path, target_size=(160, 160))
                    img = tf.keras.utils.img_to_array(img)
                    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
                    imgs.append(img)
            if len(imgs) > 1:
                people[person] = imgs
    return people

def generate_batch(people, batch_size):
    all_people = list(people.keys())
    anchors, positives, negatives = [], [], []
    
    for _ in range(batch_size):
        # Choose anchor person
        anchor_person = random.choice(all_people)
        
        # Choose anchor and positive
        a_img, p_img = random.sample(people[anchor_person], 2)
        
        # Choose negative person
        negative_person = random.choice([p for p in all_people if p != anchor_person])
        n_img = random.choice(people[negative_person])
        
        anchors.append(a_img)
        positives.append(p_img)
        negatives.append(n_img)
    
    return [np.array(anchors), np.array(positives), np.array(negatives)], np.zeros(batch_size)

def triplet_loss(alpha):
    def loss(y_true, y_pred):
        total_length = tf.shape(y_pred)[1]
        step = total_length // 3
        
        anchor = y_pred[:, 0:step]
        positive = y_pred[:, step:2*step]
        negative = y_pred[:, 2*step:]
        
        pos_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        neg_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)
        
        basic_loss = pos_dist - neg_dist + alpha
        return tf.reduce_mean(tf.maximum(basic_loss, 0.0))
    return loss

def build_model():
    base_model = MobileNetV2(input_shape=(160, 160, 3), include_top=False, weights='imagenet')
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(EMBEDDING_DIM)(x)
    embeddings = Lambda(lambda x: tf.math.l2_normalize(x, axis=1), output_shape=(EMBEDDING_DIM,), name='l2_normalize')(x)
    
    embedding_model = Model(base_model.input, embeddings)
    
    # Training model
    input_anchor = Input(shape=(160,160,3))
    input_positive = Input(shape=(160,160,3))
    input_negative = Input(shape=(160,160,3))
    
    emb_a = embedding_model(input_anchor)
    emb_p = embedding_model(input_positive)
    emb_n = embedding_model(input_negative)
    
    concatenated = tf.keras.layers.Concatenate(axis=1)([emb_a, emb_p, emb_n])
    train_model = Model(inputs=[input_anchor, input_positive, input_negative], outputs=concatenated)
    
    return embedding_model, train_model

def main():
    if not os.path.exists(DATA_DIR):
        print("Error: No aligned dataset found!")
        return
    
    print("Loading data...")
    people = load_all_data()
    
    if len(people) < 2:
        print(f"Error: Need at least 2 people, found {len(people)}")
        return
    
    print(f"Found {len(people)} people in dataset")
    print("--- BUILDING MODEL ---")
    embedding_model, train_model = build_model()
    
    train_model.compile(optimizer=Adam(learning_rate=0.0001), loss=triplet_loss(ALPHA))
    
    print("--- STARTING TRAINING ---")
    
    # Simple training loop
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch+1}/{EPOCHS}")
        epoch_loss = 0
        steps = 50
        
        for step in range(steps):
            X, y = generate_batch(people, BATCH_SIZE)
            loss = train_model.train_on_batch(X, y)
            epoch_loss += loss
            
            if step % 10 == 0:
                print(f"Step {step}/{steps}, Loss: {loss:.4f}")
        
        print(f"Epoch Loss: {epoch_loss/steps:.4f}")
    
    print("--- SAVING MODEL ---")
    embedding_model.save("my_facenet_model.h5")
    print("Model saved successfully!")

if __name__ == "__main__":
    main()