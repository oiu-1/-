import cv2
import os
import time

# 创建数据集文件夹
if not os.path.exists('dataset'):
    os.makedirs('dataset')

# 加载 OpenCV 自带的人脸检测器
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

def create_dataset(user_id, user_name):
    """
    采集人脸数据函数
    参数:
        user_id: 学号
        user_name: 姓名
    """
    cap = cv2.VideoCapture(0)
    count = 0
    sample_num = 10  # 每人只采集 10 张
    capture_delay = 2  # 拍摄间隔 2 秒

    print(f"[INFO] 开始采集 {user_name} 的人脸数据，请看摄像头...")
    print("[提示] 请尝试稍微改变表情或角度...")

    while True:
        # 先判断：够10张直接退出
        if count >= sample_num:
            break

        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            # 再次确保不超 10 张
            if count >= sample_num:
                break

            count += 1
            face_img = gray[y:y+h, x:x+w]
            resized_face = cv2.resize(face_img, (100, 100))

            file_name = f"dataset/{user_name}_{user_id}_{count}.jpg"
            cv2.imwrite(file_name, resized_face)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, f"Photos: {count}/10", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            print(f"已拍第 {count} 张，{capture_delay} 秒后拍下一张...")
            time.sleep(capture_delay)

        cv2.imshow('Collecting Faces - Press ESC to stop', frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] 采集完成！{user_name} 共保存 {count} 张照片。")

if __name__ == "__main__":
    print("=== 人脸数据录入程序 ===")
    uid = input("请输入学号（如 1001）: ")
    name = input("请输入姓名（如 ZhangSan）: ")
    create_dataset(uid, name)