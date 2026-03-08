from concurrent.futures import ProcessPoolExecutor
from typing import List, Type
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch
from torch_geometric.data import Data as pygData # type: ignore
from torch_geometric.utils import from_networkx # type: ignore
from typing import Literal

from .sudoku import Sudoku

class SudokuGraph(Sudoku):
    def __init__(self,
                 grid_size: int = 9,
                 distinct_values: np.int8 = np.int8(9),
                 box_size: int = 3,
                 set_seed: bool = False,
                 max_iter: int = 1000,
                 sudoku_difficulty: Literal['random','easy','medium','hard'] = 'random',
                 seed: int = 0) -> None:
        super().__init__(grid_size=grid_size,
                         distinct_values=distinct_values,
                         box_size=box_size,
                         set_seed=set_seed,
                         max_iter=max_iter,
                         sudoku_difficulty=sudoku_difficulty,
                         seed=seed)
        self.graph: nx.Graph = nx.Graph()

    def translate_to_graph(self) -> None:
        # Add nodes for each cell
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                value = self.grid[i, j]
                node_id = (i, j)
                self.graph.add_node(node_id, value=value)

        # Add edges and edge features (row/column/box)
        for cell_row in range(self.grid_size):
            for cell_col in range(self.grid_size):
                # Iterate over all rows after cell_row
                for next_cell_row in range(cell_row, self.grid_size):
                    # If same row, iterate over columns after cell_col
                    # If different row, iterate over columns
                    start_col = cell_col + \
                        1 if (cell_row == next_cell_row) else 0
                    for next_cell_col in range(start_col, self.grid_size):
                        node1 = (cell_row, cell_col)
                        node2 = (next_cell_row, next_cell_col)

                        is_same_row = (cell_row == next_cell_row)
                        is_same_col = (cell_col == next_cell_col)
                        is_same_box = (
                            (cell_row // self.grid_box_size) == (next_cell_row //
                                                                 self.grid_box_size)
                            and (cell_col // self.grid_box_size) == (next_cell_col // self.grid_box_size)
                        )

                        edge_attrs = {
                            'row': int(is_same_row),
                            'col': int(is_same_col),
                            'box': int(is_same_box)
                        }
                        self.graph.add_edge(node1, node2, **edge_attrs)

    def get_pyg_representation(self, empty_count: int = 0) -> pygData:
        self.generate()
        solution = torch.tensor(self.grid.flatten(), dtype=torch.long)
        self.remove_numbers(count=empty_count)
        self.translate_to_graph()
        pyg_graph: pygData = from_networkx(
                self.graph, group_node_attrs='all', group_edge_attrs='all')
        pyg_graph.y = solution
        return pyg_graph

    def generate_pyg_data_batch(self, base: int = 2, exponent: int = 16) -> list[pygData]:
        batch = super().generate_batch(base, exponent)

        # Use first sudoku and translate it to netowrkx graph 
        # and then create pytorch geometric Dataset object from it
        self.grid = batch[0,0, :]
        self.translate_to_graph()
        pyg_graph: pygData = from_networkx(
                self.graph, group_node_attrs='all', group_edge_attrs='all')

        result: list[pygData] = list()
        for line in batch:

            # self.grid = line[0, :]
            # self.translate_to_graph()
            # pyg_graph: pygData = from_networkx(
            #     self.graph, group_node_attrs='all', group_edge_attrs='all')

            # Only set node values [Cells, 1] and target values/solved sudoku [Cells]
            # Edge indices and edge attributes (col/row/box) are the same for each sudoku,
            # no need to recreate them each time
            pyg_graph.x = torch.tensor(line[0, :].flatten()[:, np.newaxis], dtype=torch.long)
            pyg_graph.y = torch.tensor(line[1, :].flatten(), dtype=torch.long)
            result.append(pyg_graph.__copy__())
        return result
    
    def generate_parallel_batch(
        self, 
        base: int = 2, 
        exponent: int = 16, 
        num_workers_exponent: int = 3
    ) -> List[pygData]:
        """
        Generates data in parallel by splitting the exponent.
        Total samples: base^exponent
        Total workers: base^num_workers_exponent
        Samples per worker: base^(exponent - num_workers_exponent)

        Work only for default class constructor attributes
        """
        
        num_workers = base ** num_workers_exponent
        worker_exponent = exponent - num_workers_exponent
        
        if worker_exponent < 0:
            raise ValueError("num_workers_exponent cannot be greater than total exponent.")

        results: List[pygData] = []
        
        # ProcessPoolExecutor manages the individual processes
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # Dispatch tasks

            # We are initializing class with default attributes here 
            futures = [
                executor.submit(_worker_task, self.__class__, base, worker_exponent, self) 
                for _ in range(num_workers)
            ]
            
            # Collect and merge results
            for future in futures:
                results.extend(future.result())
                
        return results

    def draw_graph(
        self,
        figsize: tuple = (10, 10),
        node_size: int = 600,
        with_labels: bool = True,
        show_legend: bool = False
    ):

        plt.figure(figsize=figsize)

        # grid layout
        pos = {}
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                node_id = (i, j)
                pos[node_id] = (j, i)

        # Node colors
        node_colors = []
        for node in self.graph.nodes():
            value = self.graph.nodes[node]['value']
            if value is not None:
                node_colors.append(value % 9)
            else:
                node_colors.append(0.5)

        # Draw nodes
        nx.draw_networkx_nodes(
            self.graph, pos,
            node_color=node_colors,
            cmap=plt.cm.get_cmap('Paired'),
            node_size=node_size
        )

        # Edge styles
        edge_styles = {
            'row': {'width': 1.5, 'edge_color': 'red', 'alpha': 0.8},
            'col': {'width': 1.5, 'edge_color': 'blue', 'alpha': 0.8},
            'box': {'width': 1.5, 'edge_color': 'green', 'alpha': 0.8}
        }

        # Draw edges
        for edge_type in ['row', 'col', 'box']:
            for u, v in self.graph.edges():
                if self.graph[u][v].get(edge_type, 0) == 1:
                    nx.draw_networkx_edges(
                        self.graph, pos,
                        edgelist=[(u, v)],
                        **{**{'width': 1.0, 'alpha': 0.5}, **edge_styles[edge_type]}
                    )  # type: ignore

        # Add labels
        if with_labels:
            labels = {}
            for node in self.graph.nodes():
                value = self.graph.nodes[node]['value']
                labels[node] = str(value) if value is not None else ""
            nx.draw_networkx_labels(
                self.graph, pos, labels=labels, font_size=8)

        plt.title("Sudoku Graph")
        plt.axis('off')

        # legend
        if show_legend == True:
            legend_elements = [
                Line2D([0], [0], color='red',   lw=2, label='Row'),
                Line2D([0], [0], color='blue',  lw=2, label='Column'),
                Line2D([0], [0], color='green', lw=2, label='Box')
            ]
            plt.legend(handles=legend_elements, loc='upper right')

        plt.show()

def _worker_task(cls_type: Type, base: int, worker_exponent: int, sudoku: SudokuGraph) -> List[pygData]:
    """
    Independent worker task. 
    Instantiates a new SudokuGraph object to ensure thread/process safety.
    """
    instance = cls_type()
    instance.sudoku_difficulty = sudoku.sudoku_difficulty
    # Each worker generates base^(exponent - num_workers_exponent)
    return instance.generate_pyg_data_batch(base, worker_exponent)