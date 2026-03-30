@echo off
cd /d D:\Repositories\LLaMA8B
call D:\Applications\Anaconda3\Scripts\activate.bat llama3
echo 🧠 正在启动 QLoRA 训练任务...
python train_qlora.py
pause