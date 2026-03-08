import json
import matplotlib.pyplot as plt
import numpy as np
import torch
import os
from .sudoku import Sudoku

class TrainHistory:
    def __init__(self) -> None:
        # Initialize with empty list instances, not the list type
        self.path: str = ""
        self.history: dict = {
            "train_loss": [],
            "train_acc":  [],
            "valid_loss": [],
            "valid_acc":  [],
            "epoch_count": int,
            "train_epoch_size": int,
            "valid_epoch_size": int
        }
    
    def fill_train_paramters(self, train_epoch_size: int, valid_epoch_size: int) -> None:
        self.history["train_epoch_size"] = train_epoch_size
        self.history["valid_epoch_size"] = valid_epoch_size
        self.history["epoch_count"] = len(self.history["train_loss"])

    def save(self, path: str = "", extension: str = '.json') -> None:
        path += extension
        if path == extension and self.path != "":
            path = self.path
        else:
            raise FileNotFoundError(f"No path passed")

        with open(path, 'w') as f:
            json.dump(self.history, f, indent=4)

    def load(self, file_name: str) -> None:
        with open(file_name, 'r') as f:
            self.history = json.load(f)
        self.path = file_name

    def append(self, new_history: 'TrainHistory') -> None:
        for key in self.history.keys():
            if key in new_history.history and self.history[key] is list:
                self.history[key].extend(new_history.history[key])
    def plot(self, save_path: str | None = None) -> None:

        # Determine number of epochs from the length of one of the lists
        epochs = len(self.history["train_loss"])
        x_arr = np.arange(epochs) + 1

        fig = plt.figure(figsize=(12, 4))

        # Subplot 1: Loss
        ax = fig.add_subplot(1, 2, 1)
        ax.plot(x_arr, self.history["train_loss"], '-o', label='Train loss')
        ax.plot(x_arr, self.history["valid_loss"], '--<', label='Validation loss')
        ax.set_xlabel('Epoch', size=15)
        ax.set_ylabel('Loss', size=15)
        ax.legend(fontsize=15)
        ax.grid(True, linestyle='--', alpha=0.6)

        # Subplot 2: Accuracy
        ax = fig.add_subplot(1, 2, 2)
        ax.plot(x_arr, self.history["train_acc"], '-o', label='Train acc.')
        ax.plot(x_arr, self.history["valid_acc"], '--<', label='Validation acc.')
        ax.set_xlabel('Epoch', size=15)
        ax.set_ylabel('Accuracy', size=15)
        ax.legend(fontsize=15)
        ax.grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"Plot saved to {save_path}")
            
        plt.show()

def display_gnn_results(input_grid, gnn_output, solved_grid, figsize=(8, 8), fontsize=9):
    grid_size = 9
    grid_box_size = 3
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_aspect('equal')

    sudoku = Sudoku()
    sudoku.grid = gnn_output.cpu().numpy().reshape(9,9)
    valid_solution = sudoku.is_valid()
    # Draw the grid lines (Thick for boxes, thin for cells)
    for i in range(grid_size + 1):
        lw = 3 if i % grid_box_size == 0 else 0.5
        ax.axvline(x=i, color='black', linewidth=lw)
        ax.axhline(y=i, color='black', linewidth=lw)

    for i in range(grid_size):
        for j in range(grid_size):
            # Coordinates for text (matplotlib y starts from bottom, 
            # so we use grid_size - 1 - i to match standard array indexing)
            y_pos = grid_size - 1 - i + 0.5
            x_pos = j + 0.5
            
            orig = int(input_grid[i][j])
            pred = int(gnn_output[i][j])
            truth = int(solved_grid[i][j])

            # Coloring and text
            if orig != 0:
                # Correct Clue: Blue
                ax.text(x_pos, y_pos, str(orig), color='blue', 
                            ha='center', va='center', fontsize=fontsize+2, fontweight='bold')
                # Wrong clue returned, color cell   
                if orig != pred:
                    ax.add_patch(plt.Rectangle((j, grid_size - 1 - i), 1, 1, color='gray', alpha=0.3)) # type: ignore

            else:
                # Empty cell in input: check if model was right
                if pred == truth:
                    # Green
                    ax.add_patch(plt.Rectangle((j, grid_size - 1 - i), 1, 1, color='lightgreen', alpha=0.3)) # type: ignore
                    ax.text(x_pos, y_pos, str(pred), color='green',
                            ha='center', va='center', fontsize=fontsize, fontweight='bold')
                elif valid_solution == True:
                    ax.text(x_pos, y_pos, str(pred), color='orange',
                            ha='center', va='center', fontsize=fontsize, fontweight='bold')
                    ax.add_patch(plt.Rectangle((j, grid_size - 1 - i), 1, 1, color='lightgreen', alpha=0.3)) # type: ignore
                else:
                    # Red
                    ax.add_patch(plt.Rectangle((j, grid_size - 1 - i), 1, 1, color='salmon', alpha=0.3)) # type: ignore
                    # Format: 'Model | solved'
                    label = f"{pred}|{truth}"
                    ax.text(x_pos, y_pos, label, color='red',
                            ha='center', va='center', fontsize=fontsize-2, fontweight='bold')

    ax.set_xticks([])
    ax.set_yticks([])
    plt.title("Sudoku GNN\nBlue: Clue | Green: Correct | Red: Model|True", pad=20)
    plt.tight_layout()
    plt.show()

def save_model(model, path: str, extension: str = '.ph'): 
    if not os.path.exists('models'):
        os.makedirs('models', exist_ok=True)
    
    full_path = os.path.join('models', path + extension)
    
    torch.save(model, full_path)
    print(f"Model saved to {full_path}")

def load_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"No model found at {path}")
    
    model = torch.load(path, weights_only=False)
    model.eval() 
    return model

def load_model_weights(path: str, model_class, hidden_dim=128):
    model = model_class(hidden_dim=hidden_dim) # Reconstruct the architecture
    state_dict = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model    
