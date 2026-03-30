import os
import torch
import logging
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset

# 配置基础路径
model_id = "meta-llama/Meta-Llama-3-8B-Instruct" 
output_adapter_path = "./outputs/llama3-8b-lora"
log_dir = "./outputs/results"

# 配置终端日志输出等级
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("=== LLaMA3-8B QLoRA 终端训练任务启动 ===")
    
    # 4-bit 量化配置 (严格控制在 8GB 显存内)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    logger.info("1. 正在加载量化模型与分词器...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )
    model = prepare_model_for_kbit_training(model)

    logger.info("2. 正在注入 LoRA 适配器...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    logger.info("3. 加载本地/在线训练数据...")
    dataset = load_dataset("abhishekkrthakur/guanaco-llama2-1k", split="train")

    logger.info("4. 初始化训练参数...")
    os.makedirs(log_dir, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=log_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        optim="paged_adamw_32bit",
        save_steps=50,
        logging_steps=5,              # 增加终端日志打印频率
        learning_rate=2e-4,
        fp16=True,
        max_grad_norm=0.3,
        max_steps=100,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        report_to="none",             # 禁用 wandb 等外部记录，强制在本地终端输出
        disable_tqdm=False            # 确保终端显示进度条
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        dataset_text_field="text",
        max_seq_length=512,
        tokenizer=tokenizer,
        args=training_args,
    )

    logger.info("5. 开始在终端执行梯度下降训练...")
    trainer.train()

    logger.info("6. 训练结束，正在保存权重...")
    trainer.model.save_pretrained(output_adapter_path)
    logger.info(f"=== 任务完成！权重已安全保存至: {output_adapter_path} ===")

if __name__ == "__main__":
    main()