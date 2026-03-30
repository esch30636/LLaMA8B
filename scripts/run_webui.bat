@echo off
cd /d D:\Repositories\LLaMA8B
call D:\Applications\Anaconda3\Scripts\activate.bat llama3
echo 正在启动 LLaMA3 Web UI...
python web_ui.py
pause