from modelscope.hub.snapshot_download import snapshot_download
import os

# 将模型下载到您规划好的 D 盘 models 文件夹中
cache_directory = r"D:\Repositories\LLaMA8B\models"
os.makedirs(cache_directory, exist_ok=True)

print("🚀 开始从魔搭社区高速下载 LLaMA-3-8B-Instruct...")
model_dir = snapshot_download(
    'LLM-Research/Meta-Llama-3-8B-Instruct', 
    cache_dir=cache_directory
)

print(f"✅ 下载完成！模型已保存在: {model_dir}")