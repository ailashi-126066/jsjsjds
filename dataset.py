import json
from torch.utils.data import Dataset
from PIL import Image
import os
import random

class MyImageInstructionDataset(Dataset):
    def __init__(self, json_path, transform=None, image_root="/mnt"):
        """
        Args:
            json_path (str): 数据集 JSON 文件的路径
            transform: 可选，对图像的预处理操作
            image_root (str): 图片路径的前缀，用于拼接完整路径
        """
        with open(json_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        
        # 去除异常数据（确保question、analysis和image_path都存在）
        self.data = [
            sample for sample in self.data 
            if sample and sample.get("question") and sample.get("analysis") and sample.get("image_path")
        ]

        self.transform = transform
        self.image_root = image_root

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        # 获取必要字段
        question = sample["question"]
        answer = sample["analysis"]
        image_path = sample["image_path"]
        
        # 拼接完整图片路径
        if self.image_root:
            image_path = os.path.join(self.image_root, image_path.lstrip('/'))

        image = None
        for _ in range(3):
            try:
                image = Image.open(image_path).convert("RGB")
                break
            except Exception as e:
                print(f"Failed loading image from {image_path}, retrying... Exception: {e}")
                continue
        
        # 如果加载失败，随机返回另一个样本
        if image is None:
            print(f"Failed to load image from {image_path}, randomly use another item.")
            return self.__getitem__(random.randint(0, len(self.data)-1))
        
        # 应用图像变换
        if self.transform:
            image = self.transform(image)
        
        # 只返回必要的三个字段
        return {
            "image": image,
            "question": question,
            "answer": answer
        }
