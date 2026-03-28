import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ===================== 页面配置 =====================
st.set_page_config(
    page_title="人脸识别系统",
    page_icon="😀",
    layout="centered"
)

# ===================== 加载资源 =====================
@st.cache_resource
def load_resources():
    """缓存加载的模型和资源"""
    try:
        model = load_model('face_recognition_model.h5')
        label_dict = np.load('label_dict.npy', allow_pickle=True).item()
        reverse_label_dict = {v: k for k, v in label_dict.items()}
        return model, reverse_label_dict
    except:
        return None, None

model, reverse_label_dict = load_resources()
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# ===================== 页面标题 =====================
st.title("😀 智能班级人脸考勤系统")
st.markdown("> 基于 **CNN 卷积神经网络** 的实时识别演示")

# ===================== 主界面 =====================
if model is None:
    st.error("❌ 未检测到模型文件! 请先运行 `02_train_cnn.py` 进行训练。")
else:
    st.success(f"✅ 模型加载成功! 可识别 {len(reverse_label_dict)} 位用户。")

    run = st.checkbox('📷 启动摄像头')
    FRAME_WINDOW = st.image([])

    if run:
        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # 镜像翻转
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                try:
                    # 预处理
                    resized = cv2.resize(face_roi, (100, 100))
                    normalized = resized / 255.0
                    reshaped = np.reshape(normalized, (1, 100, 100, 1))

                    # 预测
                    prediction = model.predict(reshaped, verbose=0)
                    confidence = np.max(prediction)

                    # 判断识别结果
                    if confidence > 0.80:
                        predicted_id = np.argmax(prediction)
                        name = reverse_label_dict.get(predicted_id, "Unknown")
                        color = (0, 255, 0)  # 绿色 - 识别成功
                        text = f"{name} ({confidence*100:.1f}%)"
                    else:
                        name = "Unknown"
                        color = (0, 0, 255)  # 红色 - 识别失败
                        text = "Unknown"

                    # 绘制边框和文字
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, text, (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                except:
                    pass

            # 显示画面
            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels='RGB')

    else:
        st.info("👉 勾选上方的复选框以启动摄像头识别...")