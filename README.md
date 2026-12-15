# blau

This repository contains:
 - a Rust implementation of the core Blau game logic and pure-raw Tri-Axial AlphaZero MCTS agents
 - a Python binding to the Rust code
 - self-play and AlphaZero training scripts (`scripts/self_play.py`, `scripts/train_alphazero.py`)

## Usage

Test the Rust code:

```sh
cargo test
```

Python workflows use [`uv`](https://docs.astral.sh/uv/), which creates `.venv` and builds the PyO3 Rust extension automatically on `uv run` (or run `uv sync` to set up `.venv` directly):

Run the self-play evaluation script:

```sh
uv run --group self-play scripts/self_play.py --plot
```

Run the AlphaZero training script (or verify Rust/JAX parity):

```sh
uv run --group train scripts/train_alphazero.py --verify_parity
```
