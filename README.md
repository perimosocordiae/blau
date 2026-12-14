# blau

This repository contains:
 - a Rust implementation of the core Blau game logic and pure-raw Tri-Axial AlphaZero MCTS agents
 - a Python binding to the Rust code
 - self-play and AlphaZero training scripts (`scripts/self_play.py`, `scripts/train_alphazero.py`)

## Usage

Test the Rust code:

```
cargo test
```

Build and install the Python package:

```
pip install --user -e .
```

Run the self-play script (requires extra deps):

```
pip install --user pandas matplotlib scipy
python3 scripts/self_play.py --plot
```
