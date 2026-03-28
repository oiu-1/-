import os
import numpy as np
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

print("[INFO] 正在加载数据...")
data = []
labels = []
label_dict = {}
current_id = 0

# 1. 遍历 dataset 文件夹加载数据
for file in os.listdir('dataset'):
    if file.endswith('.jpg'):
        name = file.split('_')[0]

        if name not in label_dict:
            label_dict[name] = current_id
            current_id += 1

        img_path = os.path.join('dataset', file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = img / 255.0  # 归一化

        data.append(img)
        labels.append(label_dict[name])

# 数据检查: 至少需要 2 个人才能训练
if current_id < 2:
    print("\n[错误] 数据不足! 至少需要录入 2 个不同用户的人脸数据才能训练模型。")
    print("请运行 01_create_dataset.py 录入更多用户。")
    exit()

# 数据预处理
X = np.array(data).reshape(-1, 100, 100, 1)
y = np.array(labels)
y = to_categorical(y, num_classes=current_id)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
print(f"[INFO] 数据加载完成。共有 {current_id} 个用户, {len(X)} 张图片。")

# 2. 构建简单的 CNN 模型 (适合教学)
model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 1)))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))
model.add(Flatten())
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(current_id, activation='softmax'))  # 输出层节点数 = 人数

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 3. 训练模型
print("[INFO] 开始训练模型...")
model.fit(X_train, y_train,
          epochs=15,
          validation_data=(X_test, y_test),
          verbose=1)

# 4. 保存模型
model.save('face_recognition_model.h5')
np.save('label_dict.npy', label_dict)
print("[INFO] 训练完成! 模型已保存。")