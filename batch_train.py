import os
import json
import subprocess
import sys
import time
import yaml

def auto_infer_dataset_name(base_dir):
    """从base_dir自动推断数据集名称"""
    # 移除路径前缀和后缀
    dataset_name = base_dir.replace('./data/', '').replace('data/', '').strip('/')
    
    # 检查对应的训练和验证文件是否存在
    train_file = os.path.join(base_dir, f"{dataset_name}_train.txt")
    val_file = os.path.join(base_dir, f"{dataset_name}_val.txt")
    
    if os.path.exists(train_file) and os.path.exists(val_file):
        return dataset_name
    else:
        print(f"⚠️ 警告: 无法为 {base_dir} 找到对应的训练/验证文件")
        print(f"   期望文件: {train_file}, {val_file}")
        return None

def run_experiments():
    """读取YAML配置并运行所有实验"""

    config_file = "train_Ablation.yaml"
    
    # 检查配置文件是否存在
    if not os.path.exists(config_file):
        print(f"❌ 配置文件不存在: {config_file}")
        print("请确保 exp.yaml 文件在当前目录下")
        return
    
    # 读取配置文件
    with open(config_file, 'r', encoding='utf-8') as f:
        experiments = yaml.safe_load(f)['experiments']
    
    print(f"📖 加载配置文件: {config_file}")
    
    # 自动补全train_file_dir和val_file_dir
    print("🔧 检查并自动补全配置...")
    for i, exp in enumerate(experiments):
        if 'base_dir' in exp:
            dataset_name = auto_infer_dataset_name(exp['base_dir'])
            if dataset_name:
                # 自动补全缺失的train_file_dir
                if 'train_file_dir' not in exp:
                    exp['train_file_dir'] = f"{dataset_name}_train.txt"
                    print(f"  ✅ 实验 {i+1}: 自动设置 train_file_dir = {exp['train_file_dir']}")
                
                # 自动补全缺失的val_file_dir
                if 'val_file_dir' not in exp:
                    exp['val_file_dir'] = f"{dataset_name}_val.txt"
                    print(f"  ✅ 实验 {i+1}: 自动设置 val_file_dir = {exp['val_file_dir']}")
    
    print(f"📊 总共 {len(experiments)} 个实验")
    
    # 显示实验列表
    print("\n📋 实验列表:")
    for i, exp in enumerate(experiments):
        opt_info = ""
        if "optimizer" in exp:
            opt_info = f", 优化器={exp['optimizer']['type']}"
        print(f"  {i+1}. {exp['model']} on {exp.get('base_dir', 'N/A')} - batch_size={exp['batch_size']}, lr={exp['base_lr']}, epochs={exp['epochs']}{opt_info}")
    
    # 确认开始
    user_input = input("\n⚠️ 开始训练? (y/n): ")
    if user_input.lower() != 'y':
        print("❌ 训练已取消")
        return
    
    # 运行实验
    results = []
    start_time = time.time()
    
    for i, exp in enumerate(experiments):
        print(f"\n{'='*60}")
        print(f"🚀 实验 {i+1}/{len(experiments)}: {exp['model']}")
        print(f"{'='*60}")
        
        # 构建命令
        cmd = [
            "python", "train.py",
            "--model", exp["model"],
            "--batch_size", str(exp["batch_size"]),
            "--base_lr", str(exp["base_lr"]),
            "--epochs", str(exp["epochs"]),
            "--train_file_dir", exp["train_file_dir"],
            "--val_file_dir", exp["val_file_dir"],
            "--base_dir", str(exp["base_dir"])
        ]
        
        # 添加优化器参数
        if "optimizer" in exp:
            optimizer_config = exp["optimizer"]
            cmd.extend(["--optimizer_type", optimizer_config["type"]])
            cmd.extend(["--weight_decay", str(optimizer_config.get("weight_decay", 1e-4))])
            if "momentum" in optimizer_config:
                cmd.extend(["--momentum", str(optimizer_config["momentum"])])
        
        print(f"执行: {' '.join(cmd)}")
        
        exp_start = time.time()
        try:
            result = subprocess.run(cmd, check=True)
            exp_duration = time.time() - exp_start
            print(f"✅ 实验 {i+1} 完成! 用时: {exp_duration/60:.1f} 分钟")
            results.append({"experiment": i+1, "model": exp["model"], "success": True, "duration_min": exp_duration/60})
        except subprocess.CalledProcessError as e:
            exp_duration = time.time() - exp_start
            print(f"❌ 实验 {i+1} 失败! 错误码: {e.returncode}")
            results.append({"experiment": i+1, "model": exp["model"], "success": False, "duration_min": exp_duration/60})
            
            # 询问是否继续
            user_input = input("是否继续下一个实验? (y/n): ")
            if user_input.lower() != 'y':
                break
    
    # 总结
    total_duration = time.time() - start_time
    successful = sum(1 for r in results if r["success"])
    
    print(f"\n{'='*60}")
    print(f"🎊 批量训练完成!")
    print(f"⏱️ 总用时: {total_duration/3600:.2f} 小时")
    print(f"📊 成功率: {successful}/{len(results)}")
    print(f"{'='*60}")
    
    # 详细结果
    print("\n📈 详细结果:")
    for r in results:
        status = "✅" if r["success"] else "❌"
        print(f"  {status} {r['model']}: {r['duration_min']:.1f}分钟")

if __name__ == "__main__":
    print("🔥 批量训练系统 (YAML版本)")
    print("📁 配置文件: exp.yaml")
    print()
    run_experiments() 