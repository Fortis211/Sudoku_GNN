
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data as pygData # type: ignore
from torch_geometric.utils import from_networkx # type: ignore
from torch_geometric.loader import DataLoader # type: ignore
from torch_geometric.nn import GINEConv, LayerNorm # type: ignore

from .sudokuGraph import SudokuGraph
from .utils import TrainHistory, display_gnn_results

class SudokuGNN(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=12):
        super().__init__()
        self.embedding = nn.Embedding(10, hidden_dim) 
        
        self.edge_mlp = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        for _ in range(num_layers):
            # MLP for GINE
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.ReLU(),
                nn.Linear(hidden_dim * 2, hidden_dim)
            )
            self.convs.append(GINEConv(mlp))
            self.norms.append(LayerNorm(hidden_dim))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), # * 2 - last concat with initial clues
            nn.ReLU(),
            nn.Linear(hidden_dim, 9) 
        )

    def forward(self, data):
        x, edge_index, edge_attr = data.x.view(-1).long(), data.edge_index, data.edge_attr.float()

        # Save initial clues
        h_initial = self.embedding(x)
        h = h_initial
        
        e = self.edge_mlp(edge_attr)

        for conv, norm in zip(self.convs, self.norms):
            h_resid = h
            h = conv(h, edge_index, e)
            h = F.relu(h)
            h = norm(h)
            h = h + h_resid # Residual connection

        # Concatenate final state with the starting state
        # prevent model from "forgetting" original clues
        h_final = torch.cat([h, h_initial], dim=-1)
        
        return self.classifier(h_final)
    
class EdgeUpdateSudokuGNN(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=12):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(11, hidden_dim)
        
        # Initial projection of [row, col, box]
        self.edge_init = nn.Linear(3, hidden_dim)

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                # Edge: (src_node, dst_node, old_edge) -> new_edge
                'edge_up': nn.Sequential(
                    nn.Linear(hidden_dim * 3, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim)
                ),
                'node_up': GINEConv(nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim * 2),
                    nn.ReLU(),
                    nn.Linear(hidden_dim * 2, hidden_dim)
                )),
                'norm': LayerNorm(hidden_dim)
            }))

        self.classifier = nn.Linear(hidden_dim, 9)

    def forward(self, data):
        x = data.x.view(-1).long()
        edge_index = data.edge_index
        row, col = edge_index # Indices of source and destination nodes

        # Initialize
        h = self.embedding(x)
        e = self.edge_init(data.edge_attr.float())

        # Edge & Node Updates
        for layer in self.layers:
            # Edge
            # Concatenate source node, destination node, and current edge
            e_combined = torch.cat([h[row], h[col], e], dim=-1)
            e = e + layer['edge_up'](e_combined) # type: ignore # Residual edge update
            
            # Node
            h_res = h
            h = layer['node_up'](h, edge_index, edge_attr=e) # type: ignore
            h = F.relu(h)
            h = layer['norm'](h) # type: ignore
            h = h + h_res # Residual node update

        return self.classifier(h)    
    

def train_sudoku(model: SudokuGNN | EdgeUpdateSudokuGNN, 
                 optimizer: torch.optim.Adam, 
                 loss_fn: nn.CrossEntropyLoss, 
                 device: torch.device,
                 val_dset_exp: int = 12, 
                 train_dset_exp: int = 12, 
                 num_epochs: int = 10 ) -> TrainHistory:
    
    history: TrainHistory = TrainHistory()
    sudoku: SudokuGraph = SudokuGraph()

    valid_dataset: list[pygData] = sudoku.generate_parallel_batch(base=2, exponent=val_dset_exp)
    valid_loader: DataLoader = DataLoader(valid_dataset, batch_size=64, shuffle=False)

    for epoch in range(num_epochs):
        ### Train 
        # Generate data new train data
        train_dataset: list[pygData] = sudoku.generate_parallel_batch(base=2, exponent=train_dset_exp)
        train_loader: DataLoader = DataLoader(train_dataset, batch_size=64, shuffle=False)

        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            out = model(batch) 
            target = batch.y.long() - 1

            # Consider only cells that were empty
            mask = (batch.x.view(-1) == 0)
            masked_out = out[mask]
            masked_y = target[mask] 
                
            loss = loss_fn(masked_out, masked_y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) #Helps preventing gradient explosion
            optimizer.step()
            
            # Accumulate loss
            train_loss += loss.item()
            
            # Accuracy
            pred = torch.argmax(masked_out, dim=1)
            train_correct += (pred == masked_y).sum().item()
            train_total += masked_y.size(0) 

        # Normalize by number of batches for loss, and total cells for accuracy
        epoch_train_loss = train_loss / len(train_loader)
        epoch_train_acc = train_correct / train_total

        ### Validation 
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for batch in valid_loader:
                batch = batch.to(device)
                out = model(batch)
                target = batch.y.long() - 1

                mask = (batch.x.view(-1) == 0)
                masked_out = out[mask]
                masked_y = target[mask] 

                val_loss += loss_fn(masked_out, masked_y).item()
                val_correct += (torch.argmax(masked_out, dim=1) == masked_y).sum().item()
                val_total += masked_y.size(0)

        epoch_val_loss = val_loss / len(valid_loader)
        epoch_val_acc = val_correct / val_total
        
        # Store history
        history.history["train_loss"].append(epoch_train_loss)
        history.history["train_acc"].append(epoch_train_acc)
        history.history["valid_loss"].append(epoch_val_loss)
        history.history["valid_acc"].append(epoch_val_acc)

        if epoch % 2 == 0:
            print(f'Epoch {epoch+1:02d}: Loss={epoch_train_loss:.4f}, Acc={epoch_train_acc:.4f} | '
                  f'Val Loss={epoch_val_loss:.4f}, Val Acc={epoch_val_acc:.4f}')

    return history    

@torch.no_grad()
def test_model(model: SudokuGNN | EdgeUpdateSudokuGNN, device: torch.device):
    sudoku: SudokuGraph = SudokuGraph()
    dataset: list[pygData] = sudoku.generate_pyg_data_batch(base=2, exponent=4)
    loader: DataLoader = DataLoader(dataset, batch_size=1, shuffle=False)
    for line in loader:
        line.to(device)
        out = model(line)
        display_gnn_results( input_grid=line.x.reshape(9,9),
                             gnn_output=(torch.argmax(out, dim=1).reshape(9,9) + 1),
                             solved_grid=line.y.reshape(9,9) )
        break