import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from transformers import BertTokenizer, BertModel
from feature_extraction import load_image_model

# Load TensorFlow MobileNet preprocess_input
preprocess_input = tf.keras.applications.mobilenet.preprocess_input



@st.cache(allow_output_mutation=True)
def load_model():
    return tf.keras.models.load_model("multimodal_model.h5")


@st.cache(allow_output_mutation=True)
def load_text_model():
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertModel.from_pretrained('bert-base-uncased')
    return tokenizer, model


def extract_image_features(image, model):
    image = image.resize((224, 224))  # 图像大小调整为 224x224
    image = np.expand_dims(np.array(image), axis=0)  # 增加批量维度
    image = preprocess_input(image)  # 图像预处理
    return model.predict(image)  # 提取特征


def extract_text_features(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).detach().numpy()


st.title("Multimodal Prediction")
uploaded_image = st.file_uploader("Upload Picture", type=["jpg", "png"])
text_input = st.text_input("Text Input")

if st.button("Predict"):
    if uploaded_image and text_input:
        image = Image.open(uploaded_image)
        image_model = load_image_model()
        tokenizer, text_model = load_text_model()
        model = load_model()

        # 提取图像和文本特征
        image_features = extract_image_features(image, image_model)
        text_features = extract_text_features(text_input, tokenizer, text_model)

        # 融合特征
        fused_features = np.concatenate((image_features, text_features), axis=1)

        # 模型预测
        prediction = model.predict(fused_features)
        predicted_label = np.argmax(prediction)
        st.write(f"Predicted Label: {predicted_label}")
    else:
        st.write("Please upload pictures and enter description.")
