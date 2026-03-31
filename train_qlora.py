import os
import torch
import logging
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset

# 配置基础路径
<<<<<<< HEAD
model_id = r"D:\Repositories\LLaMA8B\models\LLM-Research\Meta-Llama-3-8B-Instruct"
=======
model_id = "meta-llama/Meta-Llama-3-8B-Instruct" 
>>>>>>> 40c4a22c30c08c6397ee94b252b75e82de3dd586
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

<<<<<<< HEAD
    logger.info("3. 动态生成并手动编码数据 (最稳定原生方案)...")
    from datasets import Dataset
    import transformers

    raw_dataset = Dataset.from_list([
        {"text": "### Human: 你好！\n### Assistant: 你好！我是运行在 RTX 4060 上的本地 LLaMA-3 模型，请问有什么我可以帮您？"},
        {"text": "### Human: 请介绍一下大模型微调技术。\n### Assistant: 微调（Fine-tuning）是指在预训练模型基础上，使用特定领域的数据集进行继续训练。"},
        {"text": "### Human: 1加1等于几？\n### Assistant: 1加1等于2。"},
        {"text": "### Human: 什么是 QLoRA？\n### Assistant: QLoRA 是一种高效的模型微调技术，允许您在 8GB 显卡上训练百亿参数的模型。"}
    ])

    # 手动进行 Tokenize 和截断，严格把控 8GB 显存红线
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=512, padding="max_length")

    tokenized_dataset = raw_dataset.map(tokenize_function, batched=True)

    logger.info("4. 初始化经典 Trainer 参数...")
    os.makedirs(log_dir, exist_ok=True)
    
    # 换回最经典、没有任何兼容问题的 TrainingArguments
=======
    logger.info("3. 加载本地/在线训练数据...")
    dataset = load_dataset("abhishekkrthakur/guanaco-llama2-1k", split="train")

    logger.info("4. 初始化训练参数...")
    os.makedirs(log_dir, exist_ok=True)
>>>>>>> 40c4a22c30c08c6397ee94b252b75e82de3dd586
    training_args = TrainingArguments(
        output_dir=log_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        optim="paged_adamw_32bit",
        save_steps=50,
<<<<<<< HEAD
        logging_steps=1,              # 数据量小，改为每 1 步打印一次日志
        learning_rate=2e-4,
        fp16=True,
        max_grad_norm=0.3,
        max_steps=20,                 # 测试运行 20 步即可看到 Loss 下降
        warmup_steps=2,
        lr_scheduler_type="cosine",
        report_to="none",
        disable_tqdm=False,
    )

    logger.info("5. 开始原生 Trainer 梯度下降...")
    # 直接使用 transformers 原生 Trainer
    trainer = transformers.Trainer(
        model=model,
        train_dataset=tokenized_dataset,
        args=training_args,
        data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False)
    )

=======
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
>>>>>>> 40c4a22c30c08c6397ee94b252b75e82de3dd586
    trainer.train()

    logger.info("6. 训练结束，正在保存权重...")
    trainer.model.save_pretrained(output_adapter_path)
    logger.info(f"=== 任务完成！权重已安全保存至: {output_adapter_path} ===")

if __name__ == "__main__":
    main()