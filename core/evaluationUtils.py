
import torch
from torch_geometric.data import Data as pygData # type: ignore
from torch_geometric.loader import DataLoader # type: ignore

from .sudokuGraph import SudokuGraph
from .utils import display_gnn_results
from .PyTorchModels import SudokuGNN, EdgeUpdateSudokuGNN

@torch.no_grad()
def test_model(model: SudokuGNN | EdgeUpdateSudokuGNN, device: torch.device, empty_count: int = 0):
    sudoku: SudokuGraph = SudokuGraph()
    dataset: list[pygData] = [sudoku.get_pyg_representation(empty_count=empty_count)]
    loader: DataLoader = DataLoader(dataset, batch_size=1, shuffle=False)
    for line in loader:
        line.to(device)
        out = model(line)
        display_gnn_results( input_grid=line.x.reshape(9,9),
                             gnn_output=(torch.argmax(out, dim=1).reshape(9,9) + 1),
                             solved_grid=line.y.reshape(9,9) )
        break

@torch.no_grad()
def eval_model(model: SudokuGNN | EdgeUpdateSudokuGNN, device: torch.device, base:int=2, exponent:int=12, difficulty='random') -> list[float]:
    sudoku: SudokuGraph = SudokuGraph(sudoku_difficulty=difficulty) # type: ignore
    dataset: list[pygData] = sudoku.generate_pyg_data_batch(base=base, exponent=exponent)
    loader: DataLoader = DataLoader(dataset, batch_size=64, shuffle=False)

    correct_cells, total_cells = 0, 0
    correctly_solved, total_count = 0, 0
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        target = batch.y.long() - 1
            
        pred = torch.argmax(out, dim=1)
        is_correct = (pred == target)

        mask = (batch.x.view(-1) == 0)

        cells_count =  mask.sum().item()

        # Accuracy 
        # batch.batch tells which node belongs to which graph index
        for i in range(batch.num_graphs):
            graph_mask = (batch.batch == i) & mask
                
            if torch.all(is_correct[graph_mask]):
                correctly_solved += 1
                correct_cells += cells_count
                total_cells +=  cells_count
            else:
                # Fallback: check validity if solution isn't unique
                graph_tensor = batch.x[batch.batch == i]
                sudoku.grid = graph_tensor.cpu().numpy().reshape(9, 9)
                if sudoku.is_valid():
                    correctly_solved += 1
                    correct_cells += cells_count
                    total_cells +=  cells_count
                else:
                    correct_cells += is_correct[mask].sum().item()
                    total_cells +=  cells_count
        total_count += batch.num_graphs
    return [correct_cells / total_cells, correctly_solved / total_count]


def eval_full(model: SudokuGNN | EdgeUpdateSudokuGNN, device: torch.device) -> list:
    results = []
    for difficulty in ['random', 'easy', 'medium', 'hard']:
        accuracy, correctly_solved = eval_model(model, device, difficulty=difficulty)
        
        results.append({
            'Model': f'{type(model).__name__}',
            'Difficulty': difficulty.capitalize(),
            'Accuracy [%]': accuracy * 100.0,
            'Perfectly Solved [%]': correctly_solved * 100.0
        })
    return results

def iterative_solve(model, batch, max_iter=64, confidence_threshold=0.7):
    model.eval()
    
    # Ensure current_x is [Nodes, 1] to match batch.x expectations
    current_x = batch.x.clone().view(-1, 1)
    
    for _ in range(max_iter):
        current_empty = (current_x.view(-1) == 0)
        if not current_empty.any():
            break
            
        batch.x = current_x # Pass current state back to model
        out = model(batch) 
        
        probs = torch.softmax(out, dim=1)
        max_probs, preds = torch.max(probs, dim=1)
        
        # Grid values are indices (0-8) + 1
        grid_values = (preds + 1).view(-1, 1).to(current_x.dtype)
        
        # Mask: Must be empty AND must meet confidence
        fill_mask = current_empty & (max_probs >= confidence_threshold)
        
        if fill_mask.any():
            # Update current_x only where mask is true
            # (Note: current_empty already excludes is_clue)
            current_x[fill_mask] = grid_values[fill_mask]
        else:
            # Forced progress: find the single most confident EMPTY cell
            masked_probs = max_probs.clone()
            masked_probs[~current_empty] = -1.0 
            
            best_idx = torch.argmax(masked_probs)
            if masked_probs[best_idx] != -1.0:
                current_x[best_idx] = grid_values[best_idx]
            else:
                break # No empty cells left or model is producing no valid probs

    return current_x.view(-1) # Return flattened 1-9 values

@torch.no_grad()
def eval_model_iterative(model: SudokuGNN | EdgeUpdateSudokuGNN, device: torch.device, base:int=2, exponent:int=12, difficulty='random') -> list[float]:
    sudoku: SudokuGraph = SudokuGraph(sudoku_difficulty=difficulty) # type: ignore
    dataset: list[pygData] = sudoku.generate_pyg_data_batch(base=base, exponent=exponent)
    loader: DataLoader = DataLoader(dataset, batch_size=1, shuffle=False)

    correct_cells, total_cells = 0, 0
    correctly_solved, total_count = 0, 0
    
    for batch in loader:
        batch = batch.to(device)

        # Store original mask of what was empty at the start
        initial_empty_mask = (batch.x.view(-1) == 0)
        target = batch.y.long() 
        
        final_x = iterative_solve(model, batch) # Already filled grid
        
        final_preds = (final_x.view(-1)).long()
        is_correct = (final_preds == target)

        cells_count = initial_empty_mask.sum().item()
        graph_empty_mask = batch.batch & initial_empty_mask
                
        if torch.all(is_correct[graph_empty_mask]):
            correctly_solved += 1
            total_cells += cells_count
            correct_cells += cells_count
        else:
            # Fallback: check validity if solution isn't unique
            sudoku.grid = final_x.cpu().numpy().reshape(9, 9)
            if sudoku.is_valid():
                correctly_solved += 1
                total_cells += cells_count
                correct_cells += cells_count
            else:
                correct_cells += is_correct[initial_empty_mask].sum().item()
                total_cells += cells_count
        total_count += batch.num_graphs
        
    return [correct_cells / total_cells, correctly_solved / total_count]

def eval_iterative_full(model: SudokuGNN | EdgeUpdateSudokuGNN, device: torch.device) -> list:
    results = []
    for difficulty in ['random', 'easy', 'medium', 'hard']:
        accuracy, correctly_solved = eval_model_iterative(model, device, difficulty=difficulty)
        
        results.append({
            'Model': f'Iterative {type(model).__name__}',
            'Difficulty': difficulty.capitalize(),
            'Accuracy [%]': accuracy * 100.0,
            'Perfectly Solved [%]': correctly_solved * 100.0
        })
    return results


@torch.no_grad()
def test_model_iterative(model: SudokuGNN | EdgeUpdateSudokuGNN, device: torch.device, empty_count: int = 0):
    sudoku: SudokuGraph = SudokuGraph()
    #dataset: list[pygData] = sudoku.generate_pyg_data_batch(base=2, exponent=4)
    dataset: list[pygData] = [sudoku.get_pyg_representation(empty_count=empty_count)]
    loader: DataLoader = DataLoader(dataset, batch_size=1, shuffle=False)
    for line in loader:
        line.to(device)
        input = line.x.clone().reshape(9,9)
        out = iterative_solve(model,line)
        display_gnn_results( input_grid=input,
                             gnn_output=out.view(9,9),
                             solved_grid=line.y.reshape(9,9) )
        break