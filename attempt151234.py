import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def plot_3d_trace(filename="value_trace_data.npz"):
    print(f"Loading data from {filename}...")
    
    # 1. Load Data
    data = np.load(filename)
    X = data['X']  # Episodes
    Y = data['Y']  # Steps
    Z = data['Z']  # Value Estimate

    # 2. Setup Plot
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 3. Plot Surface
    surf = ax.plot_surface(X, Y, Z, cmap='plasma', edgecolor='none', alpha=0.9)

    # 4. Labels & Style
    ax.set_xlabel('Training Progress (Episode #)')
    ax.set_ylabel('Time in Episode (Step 0-50)')
    ax.set_zlabel('Predicted Value (V)')
    ax.set_title("Evolution of Value Function over Training")

    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label="Value Estimate")
    ax.view_init(elev=30, azim=-60)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_3d_trace()