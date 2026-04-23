from ultralytics import YOLO
import os
import torch
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

# 1. 初始化TensorBoard
log_dir = os.path.join("runs", datetime.now().strftime("%Y%m%d-%H%M%S"))
writer = SummaryWriter(log_dir=log_dir)

# 2. 初始化模型
model = YOLO("/mnt/weight/yolo11n.pt")

# 3. 训练参数配置
best_loss = float('inf')
best_model_path = ""

# AI辅助生成：DeepSeek-R1-0528, 2025-11-03
class TensorBoardLogger:
    def __call__(self, trainer):
        global best_loss, best_model_path
        
        # 获取训练损失（直接访问Tensor值）
        if isinstance(trainer.loss_items, torch.Tensor):
            loss_items = {
                'box_loss': trainer.loss_items[0].item(),
                'cls_loss': trainer.loss_items[1].item(),
                'dfl_loss': trainer.loss_items[2].item()
            }
        else:
            loss_items = {
                'box_loss': trainer.loss_items.get('box_loss', 0),
                'cls_loss': trainer.loss_items.get('cls_loss', 0),
                'dfl_loss': trainer.loss_items.get('dfl_loss', 0)
            }
        
        # 记录训练指标
        writer.add_scalar('Loss/train_box', loss_items['box_loss'], trainer.epoch)
        writer.add_scalar('Loss/train_cls', loss_items['cls_loss'], trainer.epoch)
        writer.add_scalar('Loss/train_dfl', loss_items['dfl_loss'], trainer.epoch)
        
        # 记录验证指标
        if hasattr(trainer, 'validator'):
            metrics = trainer.validator.metrics
            
            # 处理多类别指标（取平均值）
            writer.add_scalar('Metrics/val_precision', metrics.box.p.mean().item(), trainer.epoch)
            writer.add_scalar('Metrics/val_recall', metrics.box.r.mean().item(), trainer.epoch)
            writer.add_scalar('Metrics/val_mAP50', metrics.box.map50, trainer.epoch)
            writer.add_scalar('Metrics/val_mAP50-95', metrics.box.map, trainer.epoch)
            
            # 保存最佳模型（使用mAP50作为标准）
            current_map50 = metrics.box.map50
            writer.add_scalar('Metrics/val_mAP50', current_map50, trainer.epoch)
            
            if current_map50 > best_loss:  # 注意这里改为越大越好
                best_loss = current_map50
                best_model_path = os.path.join(trainer.save_dir, f"best_epoch{trainer.epoch}_mAP50_{current_map50:.3f}.pt")
                trainer.save(best_model_path)
                print(f"\nSaved best model: {best_model_path}")

# 4. 添加回调并开始训练
# AI辅助生成：DeepSeek-R1-0528, 2025-11-03
model.add_callback("on_fit_epoch_end", TensorBoardLogger())

results = model.train(
    data="custom_dataset.yaml",
    epochs=200,
    imgsz=640,
    batch=2,
    device=0,
    workers=4,
    lr0=0.1,
    lrf=0.01,
    weight_decay=0.0005,
    pretrained=False,
    optimizer='auto',
    seed=3407,
    deterministic=True
)

# 5. 关闭TensorBoard写入器
writer.close()

# 6. 保存最终模型
model.save("yolo11n_finetuned.pt")

if os.path.exists(best_model_path):
    best_model = YOLO(best_model_path)
    metrics = best_model.val()
    print(f"\nBest model metrics (from {best_model_path}):")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    
    # 记录最终指标
    writer.add_hparams(
        {"lr0": 0.1, "batch": 2, "epochs": 200},
        {
            "hparam/mAP50": metrics.box.map50,
            "hparam/mAP50-95": metrics.box.map,
            "hparam/best_mAP50": best_loss
        }
    )
