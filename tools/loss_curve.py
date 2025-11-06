import re
import matplotlib.pyplot as plt
import numpy as np

def parse_loss_from_log(log_file):
    """
    # Parse loss values from log file
    """
    losses = []
    with open(log_file, 'r') as f:
        for line in f:
            # Match loss pattern like "loss': tensor(0.0139, device='cuda:0')"
            match = re.search(r"'loss':\s*tensor\((\d+\.\d+)", line)
            if match:
                loss = float(match.group(1))
                losses.append(loss)
    return losses

def plot_loss_curve(losses, save_path='loss_curve.png'):
    """
    # Plot and save loss curve
    """
    plt.figure(figsize=(10, 6))
    plt.plot(losses, label='Training Loss')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.grid(True)
    plt.legend()
    
    # 添加平滑曲线
    window_size = 50
    if len(losses) > window_size:
        smoothed = np.convolve(losses, np.ones(window_size)/window_size, mode='valid')
        plt.plot(range(window_size-1, len(losses)), smoothed, 'r-', 
                label='Smoothed Loss (MA-50)', alpha=0.8)
        plt.legend()
    
    plt.savefig(save_path)
    plt.close()

if __name__ == "__main__":
    # 替换为你的日志文件路径
    log_file = "/mnt/weka/st_workspace/video-dit-ait2v_0120/slurm_logs/stage2dmd_hunyuan_audiope_540x960x65_txtemb-reflow_1741.txt"
    
    losses = parse_loss_from_log(log_file)
    if losses:
        plot_loss_curve(losses)
        print(f"共解析到 {len(losses)} 个loss值")
        print(f"最小loss: {min(losses):.4f}")
        print(f"最大loss: {max(losses):.4f}")
        print(f"平均loss: {np.mean(losses):.4f}")
    else:
        print("未找到loss值，请检查日志文件格式")