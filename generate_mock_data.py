import json
import os
import random

def generate_data(num_samples=1000):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(current_dir, "data", "train.jsonl")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # LLaMA-3 标准对话模板
    template = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{assistant}<|eot_id|>"

    print(f"🚀 开始生成 {num_samples} 条模拟微调数据...")

    with open(output_path, "w", encoding="utf-8") as f:
        for i in range(num_samples):
            # 随机生成数学运算作为示例，保证数据多样性以供模型学习
            a = random.randint(1, 1000)
            b = random.randint(1, 1000)
            op = random.choice(["+", "-", "*"])
            
            if op == "+":
                res = a + b
                question = f"请准确计算 {a} + {b} 等于多少？"
            elif op == "-":
                res = a - b
                question = f"请问 {a} 减去 {b} 的结果是多少？"
            else:
                res = a * b
                question = f"帮我算一下 {a} 乘以 {b}。"
                
            answer = f"计算结果是：{res}。"
            
            text = template.format(user=question, assistant=answer)
            record = {"text": text}
            
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"✅ 数据生成完毕！已成功保存覆盖至: {output_path}")

if __name__ == "__main__":
    generate_data(num_samples=1000)  # 在这里修改你想生成的批次数量
