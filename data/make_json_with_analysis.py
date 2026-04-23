import os
import json
import base64
import concurrent.futures
from tqdm import tqdm
import time

prompt_template = """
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

当前我给你的图片，它的行为是{violation_type}，当前图片的行为判断请严格按照我给你的指示，不可无中生有。现在请分析以下图像：
"""

# 用的是阿里云百炼
client = OpenAI(
    api_key="sk-7928e2d86d7743ea98bbcd180b4cfcc1", 
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

def encode_image_to_base64(image_path):
    """将本地图片转为Base64"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def analyze_image(image_data, violation_type):
    """调用Qwen-VL分析图片并返回文本"""
    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_template.format(violation_type=violation_type)},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/jpeg;base64,{image_data}" if isinstance(image_data, str) 
                        else image_data
                    }}
                ]
            }
        ]

        response = client.chat.completions.create(
            model="qwen-vl-plus",
            messages=messages,
            max_tokens=1024
        )
        
        # 直接提取文本内容
        raw_text = response.choices[0].message.content
        
        # 清洗文本：去除多余的JSON结构和转义字符
        clean_text = raw_text.replace('\\n', '\n')  # 取消转义换行符
        if '{"analysis": "' in clean_text:
            clean_text = clean_text.split('{"analysis": "')[1].split('"}')[0]
        elif '"analysis": "' in clean_text:
            clean_text = clean_text.split('"analysis": "')[1].split('"')[0]
        
        return {"analysis": clean_text.strip()}
        
    except Exception as e:
        print(f"分析失败: {e}")
        return None

def process_item(item, max_retries=3):
    """处理单个图片项"""
    for attempt in range(max_retries):
        try:
            if item["image_path"].startswith(("http://", "https://")):
                image_data = {"url": item["image_path"]} 
            else:
                image_data = encode_image_to_base64(item["image_path"])  # 本地图片转Base64
            
            result = analyze_image(image_data, item["category"])
            if result:
                return {
                    **item,  
                    **result  
                }
        except Exception as e:
            print(f"第{attempt+1}次尝试失败: {e}")
            time.sleep(2)
    return None

def main():
    with open('image+label+position.json', 'r', encoding='utf-8') as f:
        items = json.load(f)
    
    # 并发处理
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        results = list(tqdm(
            executor.map(process_item, items),
            total=len(items),
            desc="分析进度"
        ))
    
    with open("image+label+position+analysis.json", "w", encoding="utf-8") as f:
        json.dump([r for r in results if r], f, ensure_ascii=False, indent=2)
    print(f"分析完成，有效结果数：{len([r for r in results if r])}")

if __name__ == '__main__':
    main()