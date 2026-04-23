import os
from ultralytics import YOLO

# 获取当前脚本所在目录，用于构建绝对路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 加载模型
model = YOLO(os.path.join(BASE_DIR, "runs", "detect", "train", "weights", "best.pt"))

def detect_objects(image_path):
    """
    对图片进行目标检测，返回每个目标的类别名和边界框坐标 [x1, y1, x2, y2]
    """
    results = model(image_path)
    class_names = []
    boxes = []

    for result in results:
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                class_name = result.names[class_id]
                xyxy = [int(coord) for coord in box.xyxy[0].tolist()]
                class_names.append(class_name)
                boxes.append(xyxy)

    return class_names, boxes

# === 示例调用 ===
# if __name__ == "__main__":
#     result = detect_objects("/mnt/test_data/image_for_test4.jpg")
#     print("检测结果：")
#     print(result)
