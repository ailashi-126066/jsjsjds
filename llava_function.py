import os
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration, BitsAndBytesConfig
from PIL import Image
from utils import apply_lora, load_lora_weight
from LoRA.lora_config import LoraConfig
import re

# 获取当前脚本所在目录，用于构建绝对路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "llava-interleave-qwen-0.5b-hf")

# 固定Prompt内容
# AI辅助生成：DeepSeek-R1-0528, 2025-11-03
FIXED_PROMPT = """
您是一个地铁安全监管分析系统，请严格按以下协议执行图像分析：

### 监管分析协议
<analysis_rules>
1. 重点监测11类行为：乞讨、吃东西、斗殴、携带明火、躺卧、卖艺、携带宠物、骑行、推销、吸烟、乱扔垃圾
2. 采用两阶段输出：
   - <answer>[行为名称]/无</answer>
   - <think>仅当存在违规时输出，需包含：
     * 行为主体定位（位置/人数/衣着）
     * 关键动作证据（3项以上视觉特征）
     * 潜在风险等级评估（低/中/高）
     * 监管建议（如需要）
3. 无违规时仅输出：<answer>无</answer>
</analysis_rules>

### 思考链(CoT)规范
<reasoning_flow>
1. 全局扫描：确认车厢区域划分（座位/通道/车门等）
2. 特征匹配：比对行为特征库（如吸烟需同时满足手持物+烟雾+嘴部动作）
3. 交叉验证：排除相似行为干扰（如吃东西vs吸烟）
4. 风险评估：根据行为烈度和环境密度分级
</reasoning_flow>

### 输出示例
<positive_example>
<answer>吸烟</answer>
<think>
行为定位：3号车厢中部靠窗座位（穿红色上衣男性）
关键证据：
- 右手持白色条状物（符合香烟形态）
- 口鼻处有可见灰色烟雾
- 左手持打火机（处于开启状态）
风险评级：中（周边5米内有其他乘客）
建议：立即通知列车安全员进行劝阻
</think>
</positive_example>

<negative_example>
<answer>无</answer>
</negative_example>

### 特别监管指令
1. 严禁主观推测，所有结论必须基于视觉证据链
2. 对模糊行为采用"无证据不判定"原则
3. 高风险行为（如斗殴/明火）需额外标注紧急程度
4. 保持专业监管口吻，避免口语化表达

开始你的分析：
"""

# 模型加载
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_skip_modules=['vision_tower', 'multi_modal_projector'],
    llm_int8_threshold=6.0,
)

# 加载模型
model = LlavaForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    quantization_config=bnb_config,
)
model.generation_config.pad_token_id = 151645

# 应用LoRA参数
model = apply_lora(model, LoraConfig().target_modules, LoraConfig().rank, LoraConfig().alpha)
lora_weight = torch.load(os.path.join(BASE_DIR, "weight", "LoRA.bin"), map_location="cpu")
load_lora_weight(model, lora_weight)

model = model.to(device)
model.eval()

# 加载processor
processor = AutoProcessor.from_pretrained(MODEL_PATH)


# 封装函数
# AI辅助生成：DeepSeek-R1-0528, 2025-11-03
def analyze_image(image_path):
    """
    分析地铁图片中是否存在不文明行为

    参数:
        image_path (str): 图像文件路径
    
    返回:
        str: 模型输出文本
    """
    # 加载图片
    raw_image = Image.open(image_path).convert("RGB")

    # 构造对话输入
    conversation = [{
        "role": "user",
        "content": [
            {"type": "text", "text": FIXED_PROMPT},
            {"type": "image"},
        ],
    }]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    
    # 构造输入
    inputs = processor(
        images=raw_image,
        text=prompt,
        return_tensors='pt'
    ).to(device)

    # 推理
    output = model.generate(**inputs, max_new_tokens=300)
    
    # 解析输出
    output_text = processor.decode(output[0], skip_special_tokens=True)
    return output_text.split("assistant")[-1].strip()

def parse_llava_output(image_path):
    """
    从 LLaVA 模型输出中提取 <answer> 和 <think> 内容
    参数:
        output_text (str): LLaVA 返回的原始文本
    返回:
        Tuple[str, str]: (行为类别, 分析内容)；如果类别是“无”，则两个返回值都为空字符串
    """
    output_text = analyze_image(image_path)
    answer_match = re.search(r"<answer>(.*?)</answer>", output_text, re.DOTALL)
    think_match = re.search(r"<think>(.*?)</think>", output_text, re.DOTALL)

    answer_text = answer_match.group(1).strip() if answer_match else ""
    think_text = think_match.group(1).strip() if think_match else ""

    if answer_text == "无":
        return "", ""
    else:
        return answer_text, think_text

# === 示例调用 ===
# if __name__ == "__main__":
#     class_names, think_text = parse_llava_output("/mnt/test_data/image_for_test5.jpg")
#     print("检测结果：")
#     print(type(class_names))
#     print(think_text)
