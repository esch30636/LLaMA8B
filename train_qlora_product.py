import os
import torch
import logging
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset

# 1. 基础配置
# 动态获取绝对路径，彻底避免 Windows 路径反斜杠报错
current_dir = os.path.dirname(os.path.abspath(__file__))
model_id = os.path.join(current_dir, "models", "LLM-Research", "Meta-Llama-3-8B-Instruct") 
output_adapter_path = "./outputs/llama3-8b-lora-final"
log_dir = "./outputs/results"

data_path = os.path.join(current_dir, "data", "train.jsonl")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("=== LLaMA3-8B QLoRA 完整微调任务启动 ===")
    
    # 2. 4-bit 量化加载 (极限压榨 8GB 显存)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    logger.info("正在加载量化模型与分词器...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_config, device_map="auto"
    )
    model = prepare_model_for_kbit_training(model)

    # 3. 注入 LoRA 适配器
    lora_config = LoraConfig(
        r=16,                           # 【升级】秩从 8 提升到 16，增加模型的学习容量
        lora_alpha=32,                  # 【升级】alpha 通常设为 r 的 2 倍
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], # 【升级】全线性层微调，效果更好
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 4. 加载并编码真实本地数据集
    logger.info(f"正在加载本地真实数据集: {data_path}")
    if not os.path.exists(data_path):
        logger.error(f"找不到数据文件！请确保文件存在: {data_path}")
        return

    raw_dataset = load_dataset("json", data_files=data_path, split="train")

    # 手动截断至 512 token，保证 8GB 显卡绝对不 OOM
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=512, padding="max_length")

    logger.info("正在对数据进行 Tokenize 编码...")
    tokenized_dataset = raw_dataset.map(tokenize_function, batched=True)

    # 5. 【核心升级】全周期训练超参数
    os.makedirs(log_dir, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=log_dir,
        per_device_train_batch_size=1,  # 8GB 显存雷打不动必须是 1
        gradient_accumulation_steps=8,  # 【升级】累积步数提升到 8，等效 Batch Size = 8，让梯度下降更平滑
        optim="paged_adamw_32bit",
        save_strategy="epoch",          # 【升级】每个 Epoch 保存一次断点
        logging_steps=10,               # 每 10 步打印一次日志
        learning_rate=2e-4,
        fp16=True,
        max_grad_norm=0.3,
        num_train_epochs=3,             # 【升级】不再限制 max_steps，而是完整训练数据集 3 遍！
        warmup_ratio=0.03,              # 完整训练可以使用比例预热
        lr_scheduler_type="cosine",
        report_to="none",
        disable_tqdm=False,
    )

    logger.info("开始大规模梯度下降...")
    trainer = transformers.Trainer(
        model=model,
        train_dataset=tokenized_dataset,
        args=training_args,
        data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False)
    )

    trainer.train()

    # 6. 保存最终正式权重
    logger.info("训练圆满结束，正在保存最终权重...")
    trainer.model.save_pretrained(output_adapter_path)
    logger.info(f"=== 任务完成！正式权重已保存至: {output_adapter_path} ===")

if __name__ == "__main__":
    main()