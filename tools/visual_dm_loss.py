import re
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

def parse_loss_dm_file(filename):
    """
    Parse the loss_dm values from the log file
    """
    iterations = []
    loss_values = defaultdict(list)  # Dictionary to store multiple loss values per iteration
    
    current_iteration = 0  # Initialize an iteration counter
    
    with open(filename, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            if 'LOGO(SST) loss_dm' in line: # Changed to match the exact prefix
                # Extract all float values from the line that are part of a tensor
                # This pattern looks for 'tensor(' followed by a float number
                tensor_value_pattern = r'tensor\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)[^)]*\)'
                matches = re.findall(tensor_value_pattern, line)
                
                if matches:
                    try:
                        # Convert all captured string values to float
                        values = [float(val.strip()) for val in matches]
                        
                        # Increment iteration for each relevant line found
                        current_iteration += 1
                        iterations.append(current_iteration)
                        
                        # Store all values for this iteration
                        # Dynamically create loss keys based on the number of values found
                        for i, value in enumerate(values):
                            loss_values[f'loss_{i+1}'].append(value)
                            
                    except ValueError:
                        # Skip line if conversion fails
                        print(f"Warning: Could not parse values on line {line_num}: {line.strip()}")
                        continue
    
    return iterations, loss_values

def plot_loss_dm(iterations, loss_values, save_path='loss_dm_plot.png'):
    """
    Plot the loss_dm values over iterations
    """
    if not iterations:
        print("No iterations found to plot.")
        return

    plt.figure(figsize=(15, 10))
    
    # Create subplots for different loss components
    num_losses = len(loss_values)
    
    # Handle the case where there are no loss values
    if num_losses == 0:
        print("No loss values to plot.")
        return

    cols = min(3, num_losses)
    rows = (num_losses + cols - 1) // cols
    
    for i, (loss_name, values) in enumerate(loss_values.items()):
        plt.subplot(rows, cols, i + 1)
        plt.plot(iterations, values, 'b-', alpha=0.7, linewidth=1)
        plt.title(f'{loss_name} over Iterations', fontsize=12)
        plt.xlabel('Iteration')
        plt.ylabel('Loss Value')
        plt.grid(True, alpha=0.3)
        
        # Add statistics, check if values is not empty
        if values:
            mean_val = np.mean(values)
            std_val = np.std(values)
            plt.text(0.02, 0.98, f'Mean: {mean_val:.4f}\nStd: {std_val:.4f}', 
                    transform=plt.gca().transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        else:
            plt.text(0.02, 0.98, 'No data', 
                    transform=plt.gca().transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Also create a combined plot
    plt.figure(figsize=(12, 8))
    for loss_name, values in loss_values.items():
        if values: # Only plot if there is data
            plt.plot(iterations, values, label=loss_name, alpha=0.7, linewidth=1)
    
    plt.title('All Loss Components over Iterations', fontsize=14)
    plt.xlabel('Iteration')
    plt.ylabel('Loss Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('loss_dm_combined.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    # Create a dummy log file for testing


    filename = "/data/hongwei/st_workspace/video-dit-v2-0616-SP/slurm-345103.out"

    print("正在解析loss_dm数据...")
    iterations, loss_values = parse_loss_dm_file(filename)
    
    print(f"找到 {len(iterations)} 个迭代")
    print(f"每个迭代包含 {len(loss_values)} 个loss组件")
    
    # Print some statistics
    for loss_name, values in loss_values.items():
        if values: # Ensure values list is not empty before calculating stats
            print(f"{loss_name}: 平均值={np.mean(values):.4f}, 标准差={np.std(values):.4f}")
        else:
            print(f"{loss_name}: 没有数据")

    # Plot the results
    print("正在生成图表...")
    plot_loss_dm(iterations, loss_values)
    
    # Save data to CSV for further analysis
    import pandas as pd
    if iterations: # Only create DataFrame if there's data
        df = pd.DataFrame(loss_values)
        df['iteration'] = iterations
        df.to_csv('loss_dm_data.csv', index=False)
        print("数据已保存到 loss_dm_data.csv")
    else:
        print("没有数据可保存到CSV。")

if __name__ == "__main__":
    main()