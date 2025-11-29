import os
import tensorflow as tf

MobileNet = tf.keras.applications.MobileNet
preprocess_input = tf.keras.applications.mobilenet.preprocess_input

from transformers import DistilBertTokenizer, DistilBertModel
from PIL import Image
import numpy as np
import torch
def load_image_model():
    return MobileNet(weights='imagenet', include_top=False, pooling='avg')

def extract_image_features(image_path, model):
    image = Image.open(image_path).resize((224, 224))
    image = np.array(image)
    if len(image.shape) == 2:
        image = np.stack([image] * 3, axis=-1)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)
    features = model.predict(image)
    return features

def load_text_model():
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    model = DistilBertModel.from_pretrained('distilbert-base-uncased')
    return tokenizer, model

def extract_text_features(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    outputs = model(**inputs)
    features = outputs.last_hidden_state.mean(dim=1).detach().numpy()
    return features

if __name__ == "__main__":
    image_model = load_image_model()
    tokenizer, text_model = load_text_model()
    
    data_folder = "data"
    descriptions_path = "data/descriptions.txt"

    combined_features = []

    with open(descriptions_path, "r", encoding="utf-8") as file:
        for line in file:
            image_name, text = line.strip().split(", ")
            image_path = os.path.join(data_folder, image_name)
            try:
                # 提取图像特征
                image_features = extract_image_features(image_path, image_model)
                print(f"Extracted features for {image_name}: {image_features.shape}")
                
                # 提取文本特征
                text_features = extract_text_features(text, tokenizer, text_model)
                print(f"Extracted text features for {image_name}: {text_features.shape}")
                
                # 融合特征
                fused_features = np.concatenate((image_features, text_features), axis=1)
                print(f"Fused features shape for {image_name}: {fused_features.shape}")
                
                combined_features.append(fused_features)
            except Exception as e:
                print(f"Error processing {image_name}: {e}")

    # 保存融合特征
    combined_features = np.vstack(combined_features)
    np.save("combined_features.npy", combined_features)
    print("Combined features saved to 'combined_features.npy'")
