import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import os

# 路径配置 (与训练脚本保持一致)
<<<<<<< HEAD
model_id = r"D:\Repositories\LLaMA8B\models\LLM-Research\Meta-Llama-3-8B-Instruct"
=======
base_model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
adapter_path = "./outputs/llama3-8b-lora"
>>>>>>> 40c4a22c30c08c6397ee94b252b75e82de3dd586

print("正在初始化 Web UI，加载模型中...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16
)

tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id, 
    quantization_config=bnb_config, 
    device_map="auto"
)

# 检查是否存在刚才微调好的 LoRA 权重
if os.path.exists(adapter_path):
    print("找到本地 LoRA 权重，正在挂载适配器...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
else:
    print("未找到 LoRA 权重，将使用基础模型直接推理。")
    model = base_model

def chat_stream(message, history):
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    for user_msg, bot_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": bot_msg})
    messages.append({"role": "user", "content": message})

    input_ids = tokenizer.apply_chat_template(
        messages, 
        add_generation_prompt=True, 
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(output_ids[0][input_ids.shape[-1]:], skip_special_tokens=True)
    return response

demo = gr.ChatInterface(
    fn=chat_stream,
    title="LLaMA-3-8B 终端节点",
    description="后端支持: RTX 4060 Laptop (4-bit 量化加速推理)",
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", inbrowser=True)