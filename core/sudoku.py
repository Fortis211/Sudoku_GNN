import numpy as np
import matplotlib.pyplot as plt
from typing import Literal

class Sudoku:
    def __init__(self,
                 grid_size: int = 9,
                 distinct_values: np.int8 = np.int8(9),
                 box_size: int = 3,
                 set_seed: bool = False,
                 max_iter: int = 1000,
                 sudoku_difficulty: Literal['random','easy','medium','hard'] = 'random',
                 seed: int = 0) -> None:

        self.sudoku_difficulty: Literal['random','easy','medium','hard']  = sudoku_difficulty
        self._max_iter: int = max_iter
        self._iter: int = 0
        self.grid: np.ndarray = np.zeros([grid_size, grid_size], dtype=np.int8)
        self.grid_size: int = grid_size
        self.grid_box_size: int = box_size
        self.number_range: np.int8 = distinct_values + 1
        if set_seed == True:
            np.random.seed(seed)

    def generate(self, empty_count: int = 0) -> bool:
        row: np.ndarray = np.array([i for i in range(1, self.number_range)])
        col: np.ndarray = np.array([i for i in range(1, self.number_range)])

        max_retries = 1000
        solved = False
        for _ in range(max_retries):
            self._iter = 0
            self.grid = np.zeros(
                [self.grid_size, self.grid_size], dtype=np.int8)
            np.random.shuffle(row)
            np.random.shuffle(col)

            # Prefill row and column
            rand_row, rand_col = np.random.randint(0, self.grid_size, 2)
            middle_number = row[rand_col]
            for idx, num in enumerate(col):
                if num == middle_number:
                    col[idx], col[rand_row] = col[rand_row], col[idx]
                    break

            for i in range(self.grid_size):
                self.grid[rand_row, i] = row[i]
                self.grid[i, rand_col] = col[i]
            if self.solve_backtracking():
                solved = True
                break
        if solved == False:
            return False

        self.remove_numbers(empty_count)
        return True

    def generate_batch(self, base: int = 2,  exponent: int = 16) -> np.ndarray:
        '''
        batch - result numpy 
                NDArray [batch size = base**exponent, 
                        sudoku state [0 = unsolved 1 = solved], grid_size, grid_size]
        '''

        # Note that number of generated via backtracking algorithm, shuffeled, and reused for creating sudoku to solve is set arbitrarily
        # Example  - 2^16 ->
        # Step 1 - generete 2^8 sudokus
        # Step 2 - shuffle generated sudokus 2^4 times and add to generated results
        # Step 3 - use each full generated sudoku 2^4 times and remove random number of values (and at random places) from it
        if exponent < 0:
            return np.ndarray(0)

        generated: np.ndarray = np.zeros(shape=[(
            base**(exponent - exponent//base**2)), self.grid_size, self.grid_size], dtype=np.int8)

        count = 0
        while count < base**(exponent - exponent//base**2):
            # Step 1 - generate base ^ floor(exponent / base) solved sudokus --- root of base^exponent
            if self.generate() == True:
                generated[count, :] = self.grid.copy()
                count += 1
                # Step 2 - shuffle random columns and rows for generated solved sudoku, resulting in new valid solved sudoku
                for _ in range(base**(exponent//base**2) - 1):
                    self.shuffle()
                    generated[count, :] = self.grid.copy()
                    count += 1

        # Step 3 - remove random amount of digitn from solved sudoku, resuse same solved sudoku few times
        batch_idx: int = 0
        batch = np.zeros([base**exponent, 2, self.grid_size, self.grid_size], dtype=np.int8)
        for sudoku in generated:
            # use each few times for removing random cells
            for _ in range(base**(exponent//(base**2))):
                self.grid = sudoku.copy()
                batch[batch_idx, 1, :] = self.grid.copy() #solved sudoku
                self.remove_numbers(random=True)
                batch[batch_idx, 0, :] = self.grid.copy()
                batch_idx += 1

        return batch

    def shuffle(self, max_repeat: int = 1) -> None:
        # We could also swap whole box columns/rows but this should be enough already
        # or we could swap all numbers with each other, example - switch all 1 with 5
        repeat_swap_count = np.random.randint(1, max_repeat+1)
        for _ in range(repeat_swap_count):
            # Swap two random rows within the same box group
            # Choose a box group (0, 1, or 2)
            box_group = np.random.randint(0, self.grid_box_size)
            # Pick two rows in the group
            row1, row2 = np.random.choice(self.grid_box_size, 2, replace=False)
            row1 += box_group * self.grid_box_size   # Convert to global row index
            row2 += box_group * self.grid_box_size
            self.grid[[row1, row2], :] = self.grid[[row2, row1], :]

        repeat_swap_count = np.random.randint(0, max_repeat)
        for _ in range(repeat_swap_count):
            # Swap two random columns within the same box group
            box_group = np.random.randint(0, self.grid_box_size)
            col1, col2 = np.random.choice(self.grid_box_size, 2, replace=False)
            col1 += box_group * self.grid_box_size
            col2 += box_group * self.grid_box_size
            self.grid[:, [col1, col2]] = self.grid[:, [col2, col1]]

    def solve(self) -> None:
        if not self.solve_backtracking():
            raise Exception('No solution found')

    def solve_backtracking(self) -> bool:
        if self._iter > self._max_iter:
            return False
        self._iter += 1

        row, col = self.find_next_mrv()
        if row == -1:  # No empty cells left
            return True

        for num in range(1, self.number_range):
            if self.is_valid_placement(row, col, np.int8(num)):
                self.grid[row, col] = num
                if self.solve_backtracking():
                    return True
                self.grid[row, col] = 0
        return False

    def find_next_mrv(self) -> tuple[int, int]:
        min_options = int(self.number_range)
        best_cell: tuple[int, int] = (-1, -1)
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if self.grid[i, j] == 0:
                    options = self.count_possible_values(i, j)
                    if options < min_options:
                        min_options = options
                        best_cell = (i, j)
        return best_cell

    def count_possible_values(self, row: int, col: int) -> int:
        count = 0
        for num in range(1, self.number_range):
            if self.is_valid_placement(row, col, np.int8(num)):
                count += 1
        return count

    def remove_numbers(self, count: int = 0, random: bool = False) -> None:
        if random == True:
            match self.sudoku_difficulty:
                case 'random':
                    count = np.random.randint( 2*self.grid_size, (self.grid_size - 1) ** 2 + 1 )
                case 'easy': 
                    count = np.random.randint( 2*self.grid_size, 2*2*self.grid_size + 1) 
                case 'medium': 
                    count = np.random.randint( 2*2*self.grid_size, 3*2*self.grid_size + 1 )
                case 'hard': 
                    count = np.random.randint( 3*2*self.grid_size, (self.grid_size - 1) ** 2 + 1 )

        if count <= 0 or count >= self.grid_size ** 2:
            return

        cells = [(row, col) for row in range(self.grid_size)
                 for col in range(self.grid_size)]

        np.random.shuffle(cells)

        for idx, (row, col) in enumerate(cells):
            if idx == count:
                return
            self.grid[row, col] = 0

    def is_valid_placement(self, row: int, col: int, number: np.int8) -> bool:
        if number == 0:
            return False

        # Check row and column
        for i in range(self.grid_size):
            if i != col and self.grid[row, i] == number:
                return False
            if i != row and self.grid[i, col] == number:
                return False

        # Check box
        start_row: int = self.grid_box_size * (row // self.grid_box_size)
        start_col: int = self.grid_box_size * (col // self.grid_box_size)
        for i in range(start_row, start_row + self.grid_box_size):
            for j in range(start_col, start_col + self.grid_box_size):
                if (i == row and j == col):
                    continue
                if self.grid[i, j] == number:
                    return False
        return True

    # def is_valid(self) -> bool:
    #     # For single sudoku check this is enough, but not effective approach in general
    #     for row in range(self.grid_size):
    #         for col in range(self.grid_size):
    #             if self.is_valid_placement(row=row, col=col, number=self.grid[row, col]) == False:
    #                 return False
    #     return True
    
    def is_valid(self) -> bool:
        if (self.grid == 0).any():
                return False

        # 1. Check Rows: Each row must have unique non-zero digits
        for row in range(self.grid_size):
            if not self._is_unit_valid(self.grid[row, :]):
                return False

        # 2. Check Columns: Each column must have unique non-zero digits
        for col in range(self.grid_size):
            if not self._is_unit_valid(self.grid[:, col]):
                return False

        # 3. Check Subgrids (Blocks): 
        # Assuming grid_size is 9 and box_size is 3
        box_size = int(self.grid_size**0.5)
        for r in range(0, self.grid_size, box_size):
            for c in range(0, self.grid_size, box_size):
                block = self.grid[r:r+box_size, c:c+box_size].flatten()
                if not self._is_unit_valid(block):
                    return False

        return True

    def _is_unit_valid(self, unit: np.ndarray) -> bool:
        """Helper to check if a 1D array has duplicate numbers (excluding 0)."""
        nums = unit[unit != 0]  # Filter out empty cells
        return len(nums) == len(np.unique(nums))


    def display(self, figsize: tuple[int, int] = (5, 5), fontsize: int = 12):
        fig, ax = plt.subplots(figsize=figsize)

        ax.set_xlim(0, self.grid_size)
        ax.set_ylim(0, self.grid_size)
        ax.set_aspect('equal')

        # Draw the grid lines 
        for i in range(self.grid_size + 1):
            # Vertical lines
            linewidth = 2 if i % self.grid_box_size == 0 else 1
            ax.axvline(x=i, color='black', linewidth=linewidth)

            # Horizontal lines
            ax.axhline(y=i, color='black', linewidth=linewidth)

        # Add numbers to filled cells
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                value = self.grid[i][j]
                if value != 0:
                    ax.text(j + 0.5, i + 0.5, str(value),
                            ha='center', va='center',
                            fontsize=fontsize,
                            fontweight='bold')

        # Hide axes
        ax.set_xticks([])
        ax.set_yticks([])

        plt.tight_layout()
        plt.show()
