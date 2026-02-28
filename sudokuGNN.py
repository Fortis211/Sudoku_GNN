from utils import *
from sudoku import Sudoku


# TODO
# Batch with translate to graph
# data set with solved sudoku and maybe functionality to generate data from data set?

class SudokuGNN(Sudoku):
    def __init__(self,
                 grid_size: int = 9,
                 distinct_values: np.int8 = np.int8(9),
                 box_size: int = 3,
                 set_seed: bool = False,
                 max_iter: int = 1000,
                 seed: int = 0) -> None:
        super().__init__(grid_size=grid_size,
                         distinct_values=distinct_values,
                         box_size=box_size,
                         set_seed=set_seed,
                         max_iter=max_iter,
                         seed=seed)
        self.graph: nx.Graph = nx.Graph()

    def translate_to_graph(self) -> None:
        # Add nodes for each cell
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                value = self.grid[i, j]
                node_id = f"({i},{j})"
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
                        node1 = f"({cell_row},{cell_col})"
                        node2 = f"({next_cell_row},{next_cell_col})"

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

    def draw_graph(
        self,
        figsize: tuple = (10, 10),
        node_size: int = 600,
        with_labels: bool = True
    ):

        plt.figure(figsize=figsize)

        # grid layout
        pos = {}
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                node_id = f"({i},{j})"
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
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color='red',   lw=2, label='Row'),
            Line2D([0], [0], color='blue',  lw=2, label='Column'),
            Line2D([0], [0], color='green', lw=2, label='Box')
        ]
        plt.legend(handles=legend_elements, loc='upper right')

        plt.show()
