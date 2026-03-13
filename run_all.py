import subprocess

# 定义你的 6 个任务配置
# 格式: (数据集, 模型, 指定显卡ID)
tasks = [
    # ("BUSI",   "csnet",        0),
    # ("BUSI",   "CSNet_ResNet", 1),
    # ("BUSI",   "utanet",       2),
    ("BUSI",   "unet_resnet",  5),
    
    # ("BUSBRA", "csnet",        3),
    # ("BUSBRA", "CSNet_ResNet", 4),
    # ("BUSBRA", "utanet",       5),
    ("BUSBRA", "unet_resnet",  6),
]

processes = []

print(f"Starting {len(tasks)} training tasks in parallel...")

for dataset, model, gpu_id in tasks:
    # 构造命令
    # 注意: --device cuda:{gpu_id} 直接指定 PyTorch 使用的设备
    cmd = [
        "python", "train_segment.py",
        "--dataset", dataset,
        "--model", model,
        "--device", f"cuda:{gpu_id}"
    ]
    
    # 也可以使用 CUDA_VISIBLE_DEVICES 环境变量来控制
    # cmd_str = f"CUDA_VISIBLE_DEVICES={gpu_id} python main.py --dataset {dataset} --model {model} --device cuda:0"
    
    print(f"Launching: {dataset} + {model} on GPU {gpu_id}")
    
    # Log 文件名，方便分别查看输出
    log_file = open(f"/11_data/xzx/LNC/results/seg/logs/rain_log_{dataset}_{model}.txt", "w")
    
    # 启动子进程，非阻塞
    p = subprocess.Popen(
        cmd, 
        stdout=log_file, 
        stderr=subprocess.STDOUT
    )
    processes.append(p)

print("All tasks launched. Logs are being written to train_log_*.txt files.")
print("Waiting for completion...")

# 等待所有进程结束
for p in processes:
    p.wait()

print("All training tasks finished!")