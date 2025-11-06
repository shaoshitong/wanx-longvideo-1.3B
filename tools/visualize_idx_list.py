import matplotlib.pyplot as plt
import numpy as np

# Input data
idx_lists = [
    [65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
    [22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54],
    [54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
]
def visualize_idx_list_all(idx_lists, idx):
    # Visualization
    fig, ax = plt.subplots(figsize=(10, 3))
    colors = plt.cm.tab10(np.linspace(0, 1, len(idx_lists)))  # Generate different colors for bars
    bar_height = 0.4  # Set bar height

    def split_ranges(idx_list):
        ranges = []
        current_range = [idx_list[0]]
        for i in range(1, len(idx_list)):
            if idx_list[i] != idx_list[i - 1] + 1:
                current_range.append(idx_list[i - 1])
                ranges.append(current_range)
                current_range = [idx_list[i]]
        current_range.append(idx_list[-1])
        ranges.append(current_range)
        return ranges

    for i, idx_list in enumerate(idx_lists):
        ranges = split_ranges(idx_list)
        for r in ranges:
            ax.barh(i, r[1] - r[0] + 1, left=r[0], color=colors[i], edgecolor="black", height=bar_height)

    # Formatting the plot
    ax.set_xlabel("Index Range")
    ax.set_ylabel("Latent ID")
    ax.set_title("Visualization of idx_list Ranges")
    ax.set_yticks(range(len(idx_lists)))
    ax.set_yticklabels([f"Clip {i}" for i in range(len(idx_lists))])
    ax.grid(axis='x', linestyle='--', alpha=0.7)

    plt.tight_layout()
    # save the plot
    plt.savefig(f"tmp_data/visualize_idx_list/idx_list_at_timestep_{idx}.png")
    print(f"saved to tmp_data/visualize_idx_list/idx_list_at_timestep_{idx}.png")

if __name__ == "__main__":
    visualize_idx_list_all(idx_lists)