import json
import os
import csv

# ================= 配置区 =================
MY_NAME = "我"          # 你的名字（对应 CSV 中的 Sender 名称）
FRIEND_NAME = "朋友"    # 对方的名字
INPUT_CSV = "raw_chat.csv"
OUTPUT_JSONL = os.path.join(os.path.dirname(__file__), "data", "train.jsonl")
# ==========================================

def create_demo_csv():
    """生成示例CSV文件，指导用户填入真实数据"""
    with open(INPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Sender", "Message"])
        writer.writerow([FRIEND_NAME, "在吗？最近在搞什么？"])
        writer.writerow([MY_NAME, "在的，最近在捣鼓用大模型克隆数字分身。"])
        writer.writerow([FRIEND_NAME, "听起来很有意思，怎么做的？"])
        writer.writerow([MY_NAME, "把我们的聊天记录导出来，转换格式后微调LLaMA3就行了。"])

def convert_chat():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(current_dir, INPUT_CSV)
    
    if not os.path.exists(input_path):
        print(f"⚠️ 未找到 {INPUT_CSV}，正在生成示例文件...")
        create_demo_csv()
        print(f"✅ 已生成示例 {INPUT_CSV}。请用 Excel 打开，填入真实的聊天记录后重新运行此脚本。")
        return

    # LLaMA-3 标准对话模板
    template = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{assistant}<|eot_id|>"
    
    os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)
    
    count = 0
    with open(input_path, "r", encoding="utf-8-sig") as f_in, \
         open(OUTPUT_JSONL, "w", encoding="utf-8") as f_out:
        
        reader = csv.DictReader(f_in)
        
        user_msg_buffer = []
        for row in reader:
            sender = str(row.get('Sender', '')).strip()
            msg = str(row.get('Message', '')).strip()
            
            if not msg:
                continue
                
            if sender == FRIEND_NAME:
                # 对方连续发多条消息时进行拼接
                user_msg_buffer.append(msg)
            elif sender == MY_NAME and user_msg_buffer:
                # 遇到你的回复时，将对方之前的消息作为 user，你的回复作为 assistant，构建为一轮问答
                combined_user_msg = "\n".join(user_msg_buffer)
                
                text = template.format(user=combined_user_msg, assistant=msg)
                record = {"text": text}
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                
                count += 1
                user_msg_buffer = [] # 清空缓冲，等待开启新的一轮对话

    print(f"✅ 转换成功！共生成了 {count} 条跨轮训练数据。已保存至: {OUTPUT_JSONL}")

if __name__ == "__main__":
    convert_chat()
