import os
import re
from typing import List, Dict, Any, Optional


# ==============================================================================
# 核心功能函数 (通常不需要修改这部分)
# ==============================================================================

def parse_log_file(log_path: str) -> Optional[Dict[str, Any]]:
    """
    解析单个日志文件，找到val_iou最高的轮次及其所有验证指标。

    参数:
    log_path (str): 日志文件的完整路径。

    返回:
    一个包含最佳指标的字典，如果文件无效或未找到指标则返回 None。
    """
    best_metrics = {
        'epoch': -1,
        'val_iou': -1.0,
        'val_se': 0.0,
        'val_pc': 0.0,
        'val_f1': 0.0,
        'val_acc': 0.0
    }
    found_metrics = False

    try:
        with open(log_path, 'r', encoding='utf-8') as f:
            for line in f:
                match = re.search(
                    r"epoch\s*\[(\d+)/\d+\].*?"
                    r"val_iou\s+([\d\.]+)\s+-\s+"
                    r"val_SE\s+([\d\.]+)\s+-\s+"
                    r"val_PC\s+([\d\.]+)\s+-\s+"
                    r"val_F1\s+([\d\.]+)\s+-\s+"
                    r"val_ACC\s+([\d\.]+)",
                    line
                )

                if match:
                    found_metrics = True
                    current_iou = float(match.group(2))

                    if current_iou > best_metrics['val_iou']:
                        best_metrics['epoch'] = int(match.group(1))
                        best_metrics['val_iou'] = current_iou
                        best_metrics['val_se'] = float(match.group(3))
                        best_metrics['val_pc'] = float(match.group(4))
                        best_metrics['val_f1'] = float(match.group(5))
                        best_metrics['val_acc'] = float(match.group(6))

    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"[!] 读取或解析文件 '{log_path}' 时出错: {e}")
        return None

    return best_metrics if found_metrics else None


def print_results_table(results: List[Dict[str, Any]], primary_col_name: str):
    """
    以Markdown表格格式打印汇总结果。

    参数:
    results (List[Dict]): 包含所有指标的字典列表。
    primary_col_name (str): 第一列的名称 ('Model' 或 'Dataset')。
    """
    if not results:
        print("[!] 未找到任何有效的日志结果进行汇总。")
        return

    results.sort(key=lambda x: x['val_iou'], reverse=True)

    print("\n\n" + "=" * 90)
    print(f"{'模型训练最佳验证指标汇总':^80}")
    print("=" * 90)

    header = f"| {primary_col_name:<15} | 验证 IoU (val_iou) | 最佳轮次 (Epoch) | 验证 F1 (val_F1) | 验证 ACC (val_ACC) | 验证 SE (val_SE) | 验证 PC (val_PC) |"
    separator = "|:---|:---|:---|:---|:---|:---|:---|"
    print(header)
    print(separator)

    for res in results:
        primary_key = res.get(primary_col_name.lower(), "N/A")
        print(f"| **{primary_key:<15}** "
              f"| **{res['val_iou']:.4f}** "
              f"| {res['epoch']:<16} "
              f"| {res['val_f1']:.4f} "
              f"| {res['val_acc']:.4f} "
              f"| {res['val_se']:.4f} "
              f"| {res['val_pc']:.4f} |")
    print("=" * 90)


def summarize_models_in_dataset(dataset_path: str):
    """
    模式一：遍历指定数据集目录下的所有模型，汇总其最佳结果。
    """
    print(f"[*] 模式一: 扫描数据集目录 '{dataset_path}' 下的所有模型...")
    if not os.path.isdir(dataset_path):
        print(f"[!] 错误：路径 '{dataset_path}' 不存在或不是一个目录。")
        return

    all_results = []
    model_dirs = sorted([name for name in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, name))])

    print(f"[*] 发现 {len(model_dirs)} 个模型目录，开始分析...")
    for model_name in model_dirs:
        model_path = os.path.join(dataset_path, model_name)
        log_files = [f for f in os.listdir(model_path) if f.endswith('.txt')]
        if not log_files: continue

        log_file_path = os.path.join(model_path, log_files[0])
        print(f"  - 正在解析: {os.path.join(model_name, log_files[0])}")
        best_metrics = parse_log_file(log_file_path)
        if best_metrics:
            best_metrics['model'] = model_name
            all_results.append(best_metrics)

    print_results_table(all_results, "Model")


def summarize_model_across_datasets(checkpoints_dir: str, model_name: str):
    """
    模式二：遍历所有数据集目录，查找同一个模型的表现并汇总。
    """
    print(f"[*] 模式二: 在 '{checkpoints_dir}' 中查找模型 '{model_name}' 在所有数据集上的表现...")
    if not os.path.isdir(checkpoints_dir):
        print(f"[!] 错误：路径 '{checkpoints_dir}' 不存在或不是一个目录。")
        return

    all_results = []
    dataset_dirs = sorted(
        [name for name in os.listdir(checkpoints_dir) if os.path.isdir(os.path.join(checkpoints_dir, name))])

    print(f"[*] 发现 {len(dataset_dirs)} 个数据集目录，开始查找 '{model_name}'...")
    for dataset_name in dataset_dirs:
        model_path = os.path.join(checkpoints_dir, dataset_name, model_name)
        if not os.path.isdir(model_path): continue

        log_files = [f for f in os.listdir(model_path) if f.endswith('.txt')]
        if not log_files: continue

        log_file_path = os.path.join(model_path, log_files[0])
        print(f"  - 正在解析: {os.path.join(dataset_name, model_name, log_files[0])}")
        best_metrics = parse_log_file(log_file_path)
        if best_metrics:
            best_metrics['dataset'] = dataset_name
            all_results.append(best_metrics)

    print_results_table(all_results, "Dataset")


# ==============================================================================
# --- 主程序执行部分 ---
# ==============================================================================
if __name__ == "__main__":

    # --- 用户配置区 ---
    # 在这里选择要运行的模式并设置相应的参数。

    # --- 模式一：分析单个数据集下的所有模型 ---
    CONFIG = {
        "mode": "by-dataset",
        "dataset_path": "checkpoint/dsb18"    #HRF(256p) ddti dsb18 CVC-ColonDB(256p)  CVC-ClinicDB
    }

    # --- 模式二：分析单个模型在不同数据集下的表现 ---
    # 要使用此模式，请取消下面的注释，并注释掉上面的模式一CONFIG
    # ---
    # CONFIG = {
    #     "mode": "by-model",
    #     "checkpoints_dir": "checkpoint",  # 包含所有数据集目录的根目录
    #     "model_name": "reducedunet"       # 你想要评估的那个模型
    # }

    # --- 执行选择的模式 (通常不需要修改这部分) ---
    selected_mode = CONFIG.get("mode")

    print(f"--- 配置加载成功：准备执行模式 '{selected_mode}' ---")

    if selected_mode == "by-dataset":
        summarize_models_in_dataset(CONFIG["dataset_path"])
    elif selected_mode == "by-model":
        summarize_model_across_datasets(
            CONFIG["checkpoints_dir"],
            CONFIG["model_name"]
        )
    else:
        print(f"[!] 错误: 未知的模式 '{selected_mode}'。")
        print("[!] 请在脚本的配置区将 'mode' 设置为 'by-dataset' 或 'by-model'。")