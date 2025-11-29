import numpy as np
import tensorflow as tf


features = np.load("combined_features.npy")  
labels = np.load("labels.npy")  

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1792,)),  
    tf.keras.layers.Dense(128, activation='relu'), 
    tf.keras.layers.Dense(64, activation='relu'),   
    tf.keras.layers.Dense(10, activation='softmax') 
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("Starting model training...")
model.fit(features, labels, epochs=10, batch_size=1)

model.save("multimodal_model.h5")
print("Model saved to 'multimodal_model.h5'")
