#!/usr/bin/env python3
"""Iterated self-play training for Blau value models using JAX + optax.

Rust handles all game rules, rollouts, and feature extraction via PyO3;
Python handles self-play orchestration, JAX optimization, and JSON export.
"""

from __future__ import annotations

import json
import os
import time
from argparse import ArgumentParser
from collections import deque
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import optax

from blau import FEATURE_NAMES, BlauAgent, play_matchups

jax.config.update("jax_enable_x64", True)

PLAYER_COUNTS = (2, 3, 4)


def make_agent(
    spec_json: str,
    num_branches: int,
    max_depth: int,
    search_plies: int | None = None,
    root_branches: int | None = None,
    two_player_plies: int | None = None,
    tactical_moves: bool = False,
    direct_eval: bool = False,
    value_order_interior: bool = False,
) -> BlauAgent:
    return BlauAgent.from_model_json(
        spec_json,
        num_branches=num_branches,
        max_depth=max_depth,
        search_plies=search_plies,
        root_branches=root_branches,
        two_player_plies=two_player_plies,
        tactical_moves=tactical_moves,
        direct_eval=direct_eval,
        value_order_interior=value_order_interior,
    )


def collect_games(
    champion: BlauAgent,
    opponent_pool: list[BlauAgent],
    num_games: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Play mixed 2/3/4-player games in parallel and collect (features, margin)."""
    matchups: list[list[BlauAgent]] = []
    for game_idx in range(num_games):
        num_players = PLAYER_COUNTS[game_idx % len(PLAYER_COUNTS)]
        agents: list[BlauAgent] = [champion]
        for _ in range(num_players - 1):
            if rng.random() < 0.5 or not opponent_pool:
                agents.append(champion)
            else:
                agents.append(
                    opponent_pool[int(rng.integers(len(opponent_pool)))]
                )
        matchups.append(agents)

    _, _, features_list, targets_list = play_matchups(
        matchups, collect_features=True
    )
    x = np.asarray(features_list, dtype=np.float64)
    y = np.asarray(targets_list, dtype=np.float64)
    return x, y


def evaluate_head_to_head(
    candidate: BlauAgent,
    champion: BlauAgent,
    num_games: int,
) -> tuple[float, float]:
    """Evaluate candidate vs champion across 2/3/4-player games in parallel.

    Returns (mean_margin, win_rate) for candidate.
    """
    matchups = [
        [candidate] + [champion] * (PLAYER_COUNTS[i % len(PLAYER_COUNTS)] - 1)
        for i in range(num_games)
    ]
    _, all_margins, _, _ = play_matchups(matchups, collect_features=False)
    margins = np.asarray([m[0] for m in all_margins], dtype=np.float64)
    wins = float(np.sum(margins > 0) + 0.5 * np.sum(margins == 0))
    return float(np.mean(margins)), wins / num_games


def init_params(
    arch: str,
    in_dim: int,
    hidden_dims: list[int],
    key: jax.Array,
):
    if arch == "linear":
        return {"w": jnp.zeros((in_dim,), dtype=jnp.float64), "b": jnp.array(0.0)}
    dims = [in_dim, *hidden_dims, 1]
    layers = []
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        key, subkey = jax.random.split(key)
        scale = np.sqrt(2.0 / d_in)
        w = jax.random.normal(subkey, (d_out, d_in), dtype=jnp.float64) * scale
        b = jnp.zeros((d_out,), dtype=jnp.float64)
        layers.append((w, b))
    return layers


def apply_model(arch: str, params, x: jax.Array) -> jax.Array:
    if arch == "linear":
        return x @ params["w"] + params["b"]
    h = x
    for w, b in params[:-1]:
        h = jax.nn.relu(h @ w.T + b)
    w_out, b_out = params[-1]
    return (h @ w_out.T + b_out).squeeze(-1)


def export_model_json(
    arch: str,
    params,
    mean: np.ndarray,
    std: np.ndarray,
) -> str:
    """Fold input standardization into layer 0 and serialize as ValueModelSpec JSON."""
    if arch == "linear":
        w = np.asarray(params["w"], dtype=np.float64)
        b = float(params["b"])
        w_folded = w / std
        b_folded = b - float(np.dot(w_folded, mean))
        spec = {
            "type": "linear",
            "weights": w_folded.tolist(),
            "bias": b_folded,
        }
    else:
        layers_json = []
        for idx, (w_jax, b_jax) in enumerate(params):
            w = np.asarray(w_jax, dtype=np.float64)
            b = np.asarray(b_jax, dtype=np.float64)
            if idx == 0:
                w = w / std[None, :]
                b = b - w @ mean
            layers_json.append(
                {
                    "in_dim": int(w.shape[1]),
                    "weights": w.ravel().tolist(),
                    "biases": b.tolist(),
                }
            )
        spec = {"type": "mlp", "layers": layers_json}
    return json.dumps(spec, indent=2)


def import_model_json(
    arch: str,
    spec_json: str,
    mean: np.ndarray,
    std: np.ndarray,
):
    """Unfold raw ValueModelSpec JSON weights into standardized-input JAX params."""
    spec = json.loads(spec_json)
    if arch == "linear":
        w_raw = np.asarray(spec["weights"], dtype=np.float64)
        b_raw = float(spec["bias"])
        w = w_raw * std
        b = b_raw + float(np.dot(w_raw, mean))
        return {"w": jnp.asarray(w), "b": jnp.array(b)}
    layers = []
    for idx, layer in enumerate(spec["layers"]):
        in_dim = int(layer["in_dim"])
        b_raw = np.asarray(layer["biases"], dtype=np.float64)
        out_dim = len(b_raw)
        w_raw = np.asarray(layer["weights"], dtype=np.float64).reshape(
            (out_dim, in_dim)
        )
        if idx == 0:
            w = w_raw * std[None, :]
            b = b_raw + w_raw @ mean
        else:
            w, b = w_raw, b_raw
        layers.append((jnp.asarray(w), jnp.asarray(b)))
    return layers


def make_lr_schedule(schedule_name: str, lr: float, total_steps: int):
    total_steps = max(1, total_steps)
    if schedule_name == "constant":
        return optax.constant_schedule(lr)
    if schedule_name == "cosine":
        return optax.cosine_decay_schedule(
            init_value=lr, decay_steps=total_steps
        )
    if schedule_name == "warmup_cosine":
        warmup_steps = max(1, total_steps // 10)
        return optax.warmup_cosine_decay_schedule(
            init_value=lr * 0.05,
            peak_value=lr,
            warmup_steps=warmup_steps,
            decay_steps=max(warmup_steps + 1, total_steps),
            end_value=lr * 0.01,
        )
    raise ValueError(f"Unknown schedule: {schedule_name}")


def train_model(
    arch: str,
    x: np.ndarray,
    y: np.ndarray,
    hidden_dims: list[int],
    loss_name: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    schedule_name: str = "cosine",
    init_spec_json: str | None = None,
) -> tuple[str, float, float]:
    """Fit a Linear or MLP model on standardized features and return JSON + RMSEs."""
    rng = np.random.default_rng(seed)
    n = len(x)
    perm = rng.permutation(n)
    val_size = max(1, int(0.15 * n))
    val_idx, train_idx = perm[:val_size], perm[val_size:]

    x_train, y_train = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)

    x_train_n = jnp.asarray((x_train - mean) / std)
    y_train_j = jnp.asarray(y_train)
    x_val_n = jnp.asarray((x_val - mean) / std)
    y_val_j = jnp.asarray(y_val)

    num_train = len(x_train)
    steps_per_epoch = max(1, (num_train + batch_size - 1) // batch_size)
    schedule = make_lr_schedule(schedule_name, lr, epochs * steps_per_epoch)
    if init_spec_json is not None:
        params = import_model_json(arch, init_spec_json, mean, std)
    else:
        params = init_params(
            arch, x.shape[1], hidden_dims, jax.random.PRNGKey(seed)
        )
    optimizer = optax.adamw(learning_rate=schedule, weight_decay=weight_decay)
    opt_state = optimizer.init(params)

    def loss_fn(p, xb, yb):
        preds = apply_model(arch, p, xb)
        if loss_name == "huber":
            return jnp.mean(optax.huber_loss(preds, yb, delta=10.0))
        return jnp.mean((preds - yb) ** 2)

    @jax.jit
    def step(p, state, xb, yb):
        loss, grads = jax.value_and_grad(loss_fn)(p, xb, yb)
        updates, state = optimizer.update(grads, state, p)
        p = optax.apply_updates(p, updates)
        return p, state, loss

    for _ in range(epochs):
        order = rng.permutation(num_train)
        for start in range(0, num_train, batch_size):
            batch_idx = order[start : start + batch_size]
            params, opt_state, _ = step(
                params, opt_state, x_train_n[batch_idx], y_train_j[batch_idx]
            )

    train_preds = np.asarray(apply_model(arch, params, x_train_n))
    val_preds = np.asarray(apply_model(arch, params, x_val_n))
    train_rmse = float(np.sqrt(np.mean((train_preds - y_train) ** 2)))
    val_rmse = float(np.sqrt(np.mean((val_preds - y_val) ** 2)))

    spec_json = export_model_json(arch, params, mean, std)
    return spec_json, train_rmse, val_rmse


def main() -> None:
    ap = ArgumentParser()
    ap.add_argument("--arch", choices=["linear", "mlp"], default="linear")
    ap.add_argument(
        "--hidden",
        type=str,
        default="32,16",
        help="Comma-separated hidden layer sizes for --arch mlp",
    )
    ap.add_argument("--loss", choices=["mse", "huber"], default="mse")
    ap.add_argument(
        "--schedule",
        choices=["constant", "cosine", "warmup_cosine"],
        default="cosine",
    )
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--games_per_iter", type=int, default=300)
    ap.add_argument("--eval_games", type=int, default=120)
    ap.add_argument("--replay_window", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-2)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_branches", type=int, default=6)
    ap.add_argument(
        "--collect_depth",
        type=int,
        default=0,
        help="Search depth during self-play data collection (0 is faster)",
    )
    ap.add_argument(
        "--eval_depth",
        type=int,
        default=1,
        help="Search depth during gating evaluation",
    )
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    hidden_dims = (
        [int(h) for h in args.hidden.split(",") if h.strip()]
        if args.arch == "mlp"
        else []
    )
    rng = np.random.default_rng(args.seed)

    if args.resume is not None:
        champion_json = args.resume.read_text()
    else:
        champion_json = json.dumps({"type": "score"})

    champion_collect = make_agent(
        champion_json, args.num_branches, args.collect_depth
    )
    champion_eval = make_agent(
        champion_json, args.num_branches, args.eval_depth
    )
    # Seed opponent pool with baseline levels for diversity.
    base_opponents = [BlauAgent(0), BlauAgent(1), BlauAgent(2)]
    past_champions: deque[BlauAgent] = deque(maxlen=4)
    replay_x: deque[np.ndarray] = deque(maxlen=args.replay_window)
    replay_y: deque[np.ndarray] = deque(maxlen=args.replay_window)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    has_saved = args.resume is not None

    for it in range(1, args.iterations + 1):
        t0 = time.perf_counter()
        pool = base_opponents + list(past_champions)
        x_new, y_new = collect_games(
            champion_collect, pool, args.games_per_iter, rng
        )
        t_collect = time.perf_counter() - t0
        replay_x.append(x_new)
        replay_y.append(y_new)

        x_all = np.concatenate(list(replay_x), axis=0)
        y_all = np.concatenate(list(replay_y), axis=0)

        t1 = time.perf_counter()
        candidate_json, train_rmse, val_rmse = train_model(
            arch=args.arch,
            x=x_all,
            y=y_all,
            hidden_dims=hidden_dims,
            loss_name=args.loss,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed + it,
            schedule_name=args.schedule,
        )
        t_train = time.perf_counter() - t1

        candidate_eval = make_agent(
            candidate_json, args.num_branches, args.eval_depth
        )
        t2 = time.perf_counter()
        eval_margin, eval_win_rate = evaluate_head_to_head(
            candidate_eval, champion_eval, args.eval_games
        )
        t_eval = time.perf_counter() - t2

        promoted = (not has_saved) or (eval_margin > 0.0)
        if promoted:
            past_champions.append(champion_collect)
            champion_json = candidate_json
            champion_collect = make_agent(
                champion_json, args.num_branches, args.collect_depth
            )
            champion_eval = candidate_eval
            args.output.write_text(champion_json + "\n")
            has_saved = True

        status = "PROMOTED" if promoted else "kept"
        print(
            f"[iter {it}/{args.iterations}] "
            f"samples={len(x_all)} (+{len(x_new)}) | "
            f"rmse train={train_rmse:.2f} val={val_rmse:.2f} | "
            f"eval margin={eval_margin:+.2f} win={eval_win_rate:.1%} ({status}) | "
            f"time collect={t_collect:.1f}s train={t_train:.1f}s eval={t_eval:.1f}s"
        )

    if args.arch == "linear":
        spec = json.loads(champion_json)
        print("\nSaved linear weights:")
        for name, w in zip(FEATURE_NAMES, spec["weights"]):
            print(f"  {name:20s}: {w:+.4f}")
        print(f"  {'bias':20s}: {spec['bias']:+.4f}")
    print(f"\nCheckpoint written to {args.output}")


if __name__ == "__main__":
    main()
