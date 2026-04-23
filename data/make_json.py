import os
import json
from pathlib import Path

# AI辅助生成：DeepSeek-R1-0528, 2025-11-03
def convert_yolo_to_json(data_dir='data'):
    # 定义文件夹路径
    images_dir = os.path.join(data_dir, 'images')
    labels_dir = os.path.join(data_dir, 'labels')
    
    # 读取类别文件
    classes_file = os.path.join(labels_dir, 'classes.txt')
    with open(classes_file, 'r', encoding='utf-8') as f:
        classes = [line.strip() for line in f.readlines()]
    
    # 准备收集结果
    result = []
    
    # 遍历images文件夹中的所有图片
    for image_file in os.listdir(images_dir):
        if not image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        
        # 获取对应的label文件路径
        base_name = os.path.splitext(image_file)[0]
        label_file = os.path.join(labels_dir, f"{base_name}.txt")
        
        # 如果对应的label文件不存在，跳过
        if not os.path.exists(label_file):
            continue
        
        # 读取label文件内容
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        # 处理每个检测框
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            parts = line.split()
            if len(parts) != 5:
                continue
                
            # 解析YOLO格式
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            
            # 检查class_id是否有效
            if class_id < 0 or class_id >= len(classes):
                continue
                
            # 添加到结果中
            result.append({
                "image_path": str(Path(images_dir) / image_file),
                "category": classes[class_id],
                "bbox": [x_center, y_center, width, height]
            })
    
    # 保存为JSON文件
    output_file = os.path.join(data_dir, 'annotations.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"转换完成，结果已保存到 {output_file}")

if __name__ == '__main__':
    convert_yolo_to_json()
