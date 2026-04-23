import json

prompt = """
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
"""

def add_question_field(input_file, output_file):
    """
    为JSON文件中的每个样本添加question字段
    :param input_file: 输入JSON文件路径
    :param output_file: 输出JSON文件路径
    """
    # 读取原始JSON文件
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 为每个样本添加question字段
    for item in data:
        item['question'] = prompt
    
    # 写入新的JSON文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"处理完成，已保存到 {output_file}")

if __name__ == '__main__':
    input_json = "image+label+position+analysis.json"  
    output_json = "image+label+position+question+analysis.json" 
    
    add_question_field(input_json, output_json)