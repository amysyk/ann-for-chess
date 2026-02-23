# CLAUDE.md

This file provides guidance for AI assistants working on the `ann-for-chess` codebase.

## Project Overview

A personal machine learning project that trains a convolutional neural network (CNN) on chess games to produce an AI that can play chess against a human. Built with Python, TensorFlow/Keras, and the `python-chess` library.

The experiment was inspired by this tutorial: https://www.youtube.com/watch?v=v3jMr0Ppd9Y

## Repository Structure

```
ann-for-chess/
├── chess_engine.py   # Entire project — data loading, model definition, training, and game loop
├── README.md         # Project description and key learnings
├── LICENSE           # GNU General Public License v3
└── data/             # PGN chess game files for training (NOT committed; must be provided locally)
    └── *.pgn
└── models/           # Saved model artefacts (NOT committed; created at runtime)
    └── chess_model.keras
```

> **Note:** `data/` and `models/` directories are not tracked by git. They must exist locally before running the script.

## Dependencies

No `requirements.txt` or `pyproject.toml` exists. Install dependencies manually:

```bash
pip install python-chess numpy tensorflow
```

| Package | Minimum version | Purpose |
|---|---|---|
| `python-chess` | any recent | PGN parsing, board state, legal-move generation |
| `numpy` | any recent | Matrix/array operations |
| `tensorflow` | 2.x | Keras API for building and training the CNN |

## Running the Project

The script is a single executable file with no CLI arguments:

```bash
python chess_engine.py
```

**What happens on a full run:**

1. Loads PGN files from `data/` (up to `MAX_GAMES_TO_LOAD = 45000` games).
2. Converts every board position in every game into an 8×8×12 numpy matrix.
3. Encodes all moves as integer class labels.
4. Trains the CNN for 50 epochs (`batch_size=64`, 10 % validation split).
5. Saves the trained model to `models/chess_model.keras`.
6. Starts an interactive human-vs-AI game loop in the terminal.

**Prerequisite directories:**

```bash
mkdir -p data models
# copy your .pgn files into data/
```

**To skip re-training and load a pre-trained model**, swap the comments on lines 94–95:

```python
# model.save("models/chess_model.keras")   # comment out
model = load_model("models/chess_model.keras")  # uncomment
```

## Code Architecture

All logic lives in `chess_engine.py`. The file is structured in execution order (not import-then-call), so top-level statements run immediately on `python chess_engine.py`.

### Key functions

| Function | Lines | Description |
|---|---|---|
| `load_pgn(file_path)` | 15–23 | Opens a `.pgn` file and returns a list of `chess.pgn.Game` objects. |
| `board_to_matrix(board)` | 26–34 | Converts a `chess.Board` to an `(8, 8, 12)` numpy array. Channels 0–5 = white pieces (pawn→king), 6–11 = black pieces. |
| `create_input_for_nn(games)` | 37–46 | Iterates every move in every game to build parallel lists `X` (board matrices) and `y` (UCI move strings). |
| `encode_moves(moves)` | 48–50 | Maps unique UCI strings to integer indices; returns the encoded list and the `move_to_int` dict. |
| `predict_next_move(board)` | 65–75 | Runs one forward pass, sorts predictions, and returns the highest-confidence **legal** move. Falls back down the sorted list until a legal move is found. |

### Board representation

`board_to_matrix` encodes piece identity using the last dimension (12 channels):

- Channels 0–5: white pieces — pawn, knight, bishop, rook, queen, king (in `chess` library piece-type order, 1-indexed → subtract 1).
- Channels 6–11: black pieces — same ordering offset by 6.
- Square index 0 corresponds to `a1`; `divmod(square, 8)` maps to `(row, col)`.

### Neural network

```
Input: (8, 8, 12)
Conv2D(64,  3×3, relu)
Conv2D(128, 3×3, relu)
Flatten
Dense(256, relu)
Dense(num_unique_moves, softmax)

Optimizer : Adam (default lr)
Loss      : categorical_crossentropy
Metric    : accuracy
```

The output dimension equals the number of **unique moves seen during training**, which is not fixed. The `move_to_int` / `int_to_move` dicts (built at training time) must be in memory for inference — they are currently **not saved to disk** (marked `# to do: save` on line 79).

## Known Limitations / TODOs

- `move_to_int` is not persisted. Loading a saved model requires re-running the full data pipeline to rebuild the mapping, which defeats the purpose of saving the model.
- The game loop does not handle stalemate, draw by repetition, or the 50-move rule — only `board.is_checkmate()` terminates the loop.
- No input validation on the human move; an illegal UCI string will raise an exception.
- No version pinning for dependencies.
- No tests.
- Training data (`data/*.pgn`) and model artefacts (`models/`) are not tracked by git.

## Development Conventions

- **Single-file project**: keep all logic in `chess_engine.py` unless there is a strong reason to split it.
- **No build system**: run the script directly with `python chess_engine.py`.
- **License**: GPLv3 — any derivative work must also be GPLv3.
- **Style**: standard Python 3; no formatter or linter is enforced, but PEP 8 is a reasonable target.

## Git Workflow

The repository lives on GitHub. The default development branch is `master`. Feature work should use clearly named branches.

```bash
git checkout -b my-feature
# ... make changes ...
git add chess_engine.py
git commit -m "Short description of change"
git push -u origin my-feature
```
