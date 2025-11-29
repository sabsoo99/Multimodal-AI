import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("multimodal_model.h5")

features = np.load("combined_features.npy")

predictions = model.predict(features)

for i, pred in enumerate(predictions):
    label = np.argmax(pred)  
    confidence = np.max(pred)  
    print(f"Image {i+1}: Predicted Label -> {label}, Confidence -> {confidence:.2f}")
