#!/usr/bin/env python3
"""Long-running, resumable model arena for Blau value models.

Maintains a league of evolving contenders, fixed reference anchors (with
anchor_l2 pinned at Elo 1500 to prevent rating drift), and a hall of fame of
top historical checkpoints. Each generation:
  1. Plays parallel 2/3/4-player arena matches across all CPU cores, collecting
     Elo results and non-terminal (features, final_margin) training samples.
  2. Updates anchored Elo ratings and snapshots top-performing checkpoints.
  3. Trains each active contender for N gradient steps on the rolling replay
     buffer (warm-starting from its current weights).
  4. Persists atomic state, replay buffer, and append-only JSONL history so
     runs can safely span hours/days and resume after interruption.

Usage:
  # Run the arena (resumes automatically if --state_dir already exists)
  .venv/bin/python scripts/arena.py run --state_dir arena_runs/exp1 --duration_hours 8

  # Plot Elo and RMSE curves at any time (even while running)
  .venv/bin/python scripts/arena.py plot --state_dir arena_runs/exp1
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

# Ensure sibling scripts (train_value_model, self_play) are importable.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax
import jax.numpy as jnp
import numpy as np
import optax

from blau import FEATURE_NAMES, BlauAgent, play_matchups
from self_play import update_elos
from train_value_model import (
    PLAYER_COUNTS,
    apply_model,
    export_model_json,
    import_model_json,
    init_params,
    make_agent,
    make_lr_schedule,
)

jax.config.update("jax_enable_x64", True)

PINNED_ANCHOR_ID = "anchor_l2"
PINNED_ELO = 1500.0


@dataclass
class ContenderConfig:
    id: str
    arch: str
    hidden: list[int]
    loss: str = "mse"
    schedule: str = "warmup_cosine"
    lr: float = 5e-3
    init_lr: float = 1e-2
    weight_decay: float = 1e-4
    seed: int = 0


def default_contenders() -> list[ContenderConfig]:
    """Default league informed by LR/architecture ablations."""
    return [
        ContenderConfig(
            id="linear",
            arch="linear",
            hidden=[],
            schedule="cosine",
            lr=5e-3,
            init_lr=2e-2,
            weight_decay=1e-4,
            seed=101,
        ),
        ContenderConfig(
            id="mlp_64",
            arch="mlp",
            hidden=[64],
            schedule="warmup_cosine",
            lr=3e-3,
            init_lr=1e-2,
            weight_decay=1e-4,
            seed=102,
        ),
        ContenderConfig(
            id="mlp_32_16",
            arch="mlp",
            hidden=[32, 16],
            schedule="warmup_cosine",
            lr=3e-3,
            init_lr=1e-2,
            weight_decay=1e-4,
            seed=103,
        ),
        ContenderConfig(
            id="mlp_64_32",
            arch="mlp",
            hidden=[64, 32],
            schedule="warmup_cosine",
            lr=3e-3,
            init_lr=1e-2,
            weight_decay=1e-3,
            seed=104,
        ),
        ContenderConfig(
            id="mlp_64_32_huber",
            arch="mlp",
            hidden=[64, 32],
            loss="huber",
            schedule="warmup_cosine",
            lr=3e-3,
            init_lr=1e-2,
            weight_decay=1e-4,
            seed=105,
        ),
    ]


V1_FEATURE_MAPPING: list[str] = [
    "projected_score",
    "score_margin",
    "is_start_player",
    "col_progress",
    "color_progress",
    "my_row_progress",
    "center_weight",
    "working_fill_ratio",
    "open_working_rows",
    "round_number",
    "num_players",
]


def adapt_spec_to_current_features(spec_json: str) -> str:
    """Zero-pad an older (11-feature v1 or prefix-compatible v2) checkpoint into FEATURE_NAMES."""
    spec = json.loads(spec_json)
    target_dim = len(FEATURE_NAMES)
    name_to_idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    v1_map = [name_to_idx[name] for name in V1_FEATURE_MAPPING]

    def resolve_col_map(old_dim: int) -> list[int]:
        if old_dim == len(v1_map):
            return v1_map
        if old_dim < target_dim:
            # Prefix-compatible feature set (e.g. 46 v2 features -> 53 v3 features).
            return list(range(old_dim))
        raise ValueError(f"Unsupported feature count: {old_dim} > {target_dim}")

    if spec.get("type") == "linear":
        old_w = spec["weights"]
        if len(old_w) == target_dim:
            return spec_json
        col_map = resolve_col_map(len(old_w))
        new_w = [0.0] * target_dim
        for old_i, new_i in enumerate(col_map):
            new_w[new_i] = old_w[old_i]
        spec["weights"] = new_w
        return json.dumps(spec)

    if spec.get("type") == "mlp":
        layer0 = spec["layers"][0]
        old_in = int(layer0["in_dim"])
        if old_in == target_dim:
            return spec_json
        col_map = resolve_col_map(old_in)
        out_dim = len(layer0["biases"])
        old_w = np.asarray(layer0["weights"], dtype=np.float64).reshape(
            (out_dim, old_in)
        )
        new_w = np.zeros((out_dim, target_dim), dtype=np.float64)
        for old_i, new_i in enumerate(col_map):
            new_w[:, new_i] = old_w[:, old_i]
        layer0["in_dim"] = target_dim
        layer0["weights"] = new_w.ravel().tolist()
        return json.dumps(spec)

    return spec_json


def build_anchors(
    num_branches: int = 6,
    max_depth: int = 1,
    search_plies: int | None = None,
) -> dict[str, BlauAgent]:
    anchors = {
        "anchor_l0": BlauAgent(0),
        "anchor_l1": BlauAgent(1),
        "anchor_l2": BlauAgent(2),
        "anchor_l3": BlauAgent(3),
    }
    winner_path = (
        Path(__file__).resolve().parent.parent / "models" / "arena_winner.json"
    )
    if winner_path.exists():
        adapted = adapt_spec_to_current_features(winner_path.read_text())
        anchors["anchor_prev_rollout"] = make_agent(adapted, 6, 1)
        if search_plies is not None:
            # Keep previous champion anchored on its original rollout-based adversarial search.
            anchors["anchor_prev_adv"] = make_agent(
                adapted, 4, 0, search_plies=3, tactical_moves=True
            )
    return anchors


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def train_for_steps(
    cfg: ContenderConfig,
    x: np.ndarray,
    y: np.ndarray,
    num_steps: int,
    batch_size: int,
    seed: int,
    init_spec_json: str | None,
) -> tuple[str, float, float]:
    """Train a contender for `num_steps` gradient updates (warm-started if provided)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    perm = rng.permutation(n)
    val_size = max(1, min(4000, int(0.10 * n)))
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

    if init_spec_json is not None:
        params = import_model_json(cfg.arch, init_spec_json, mean, std)
        peak_lr = cfg.lr
    else:
        params = init_params(
            cfg.arch, x.shape[1], cfg.hidden, jax.random.PRNGKey(seed)
        )
        peak_lr = cfg.init_lr

    schedule = make_lr_schedule(cfg.schedule, peak_lr, num_steps)
    optimizer = optax.adamw(
        learning_rate=schedule, weight_decay=cfg.weight_decay
    )
    opt_state = optimizer.init(params)

    def loss_fn(p, xb, yb):
        preds = apply_model(cfg.arch, p, xb)
        if cfg.loss == "huber":
            return jnp.mean(optax.huber_loss(preds, yb, delta=10.0))
        return jnp.mean((preds - yb) ** 2)

    @jax.jit
    def step(p, state, xb, yb):
        loss, grads = jax.value_and_grad(loss_fn)(p, xb, yb)
        updates, state = optimizer.update(grads, state, p)
        p = optax.apply_updates(p, updates)
        return p, state, loss

    num_train = len(x_train)
    eff_batch = min(batch_size, num_train)
    for _ in range(num_steps):
        batch_idx = rng.integers(0, num_train, size=eff_batch)
        params, opt_state, _ = step(
            params, opt_state, x_train_n[batch_idx], y_train_j[batch_idx]
        )

    train_preds = np.asarray(apply_model(cfg.arch, params, x_train_n))
    val_preds = np.asarray(apply_model(cfg.arch, params, x_val_n))
    train_rmse = float(np.sqrt(np.mean((train_preds - y_train) ** 2)))
    val_rmse = float(np.sqrt(np.mean((val_preds - y_val) ** 2)))
    spec_json = export_model_json(cfg.arch, params, mean, std)
    return spec_json, train_rmse, val_rmse


def recenter_elos(elos: dict[str, float]) -> None:
    """Shift all Elo ratings by a constant so PINNED_ANCHOR_ID stays at 1500."""
    if PINNED_ANCHOR_ID in elos:
        shift = PINNED_ELO - elos[PINNED_ANCHOR_ID]
        for k in elos:
            elos[k] += shift


def sample_matchups(
    contender_ids: list[str],
    anchor_ids: list[str],
    hof_ids: list[str],
    num_games: int,
    rng: np.random.Generator,
) -> list[list[str]]:
    """Sample mixed 2/3/4-player arena matchups balancing contender vs contender,
    anchor calibration, and hall-of-fame retention."""
    matchups: list[list[str]] = []
    all_others = contender_ids + anchor_ids + hof_ids
    for i in range(num_games):
        num_players = PLAYER_COUNTS[i % len(PLAYER_COUNTS)]
        # Every game seats a contender first so all contenders get steady data.
        c0 = contender_ids[i % len(contender_ids)]
        seats = [c0]
        r = rng.random()
        if r < 0.55 and len(contender_ids) >= 2:
            # Contender vs contenders (high-level self-play).
            pool = contender_ids
        elif r < 0.80:
            # Contender vs anchors (keeps Elo anchored across generations).
            pool = anchor_ids + contender_ids
        else:
            # Contender vs hall-of-fame + mixed pool (prevents forgetting).
            pool = (hof_ids if hof_ids else anchor_ids) + contender_ids
        for _ in range(num_players - 1):
            pick = pool[int(rng.integers(len(pool)))] if pool else all_others[0]
            seats.append(pick)
        rng.shuffle(seats)
        matchups.append(seats)
    return matchups


def run_arena(args) -> None:
    state_dir: Path = args.state_dir
    ckpt_dir = state_dir / "checkpoints"
    state_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    state_file = state_dir / "state.json"
    history_file = state_dir / "history.jsonl"
    replay_file = state_dir / "replay_buffer.npz"

    stop_requested = False

    def handle_signal(signum, _frame):
        nonlocal stop_requested
        print(
            f"\nReceived signal {signum}; finishing current generation and saving state...",
            flush=True,
        )
        stop_requested = True

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    anchors = build_anchors(
        args.num_branches, args.max_depth, args.search_plies
    )
    anchor_ids = list(anchors.keys())

    if state_file.exists():
        state = json.loads(state_file.read_text())
        contenders = [ContenderConfig(**c) for c in state["contenders"]]
        elos: dict[str, float] = state["elos"]
        best_elos: dict[str, float] = state["best_elos"]
        hof: list[dict] = state["hof"]
        gen: int = state["gen"]
        total_games: int = state["total_games"]
        elapsed_prior: float = state["elapsed_s"]
        print(
            f"Resuming arena from {state_dir} at generation {gen} "
            f"({total_games} games played).",
            flush=True,
        )
    else:
        contenders = default_contenders()
        elos = {aid: PINNED_ELO for aid in anchor_ids}
        for c in contenders:
            elos[c.id] = PINNED_ELO
        best_elos = {c.id: -1e9 for c in contenders}
        hof = []
        gen = 0
        total_games = 0
        elapsed_prior = 0.0
        print(
            f"Starting new arena in {state_dir} with {len(contenders)} contenders.",
            flush=True,
        )

    contender_ids = [c.id for c in contenders]
    rng = np.random.default_rng(args.seed + gen)

    # Load replay buffer if present.
    if replay_file.exists():
        data = np.load(replay_file)
        replay_x = data["x"].astype(np.float64)
        replay_y = data["y"].astype(np.float64)
    else:
        replay_x = None
        replay_y = None

    # Load existing contender specs if resuming, else start from None (bootstrap).
    contender_specs: dict[str, str | None] = {}
    for c in contenders:
        latest = ckpt_dir / f"{c.id}_latest.json"
        contender_specs[c.id] = latest.read_text() if latest.exists() else None

    def make_contender_agent(spec_json: str) -> BlauAgent:
        return make_agent(
            spec_json,
            args.num_branches,
            args.max_depth,
            search_plies=args.search_plies,
            root_branches=args.root_branches,
            two_player_plies=args.two_player_plies,
            tactical_moves=args.tactical_moves,
            direct_eval=args.direct_eval,
            value_order_interior=args.value_order_interior,
        )

    # Load Hall-of-Fame agents.
    hof_agents: dict[str, BlauAgent] = {}
    for entry in hof:
        p = state_dir / entry["path"]
        if p.exists():
            hof_agents[entry["id"]] = make_contender_agent(p.read_text())

    # Build current agent pool for contenders (untrained ones start as ScoreValueModel).
    score_spec = json.dumps({"type": "score"})

    def build_contender_agents() -> dict[str, BlauAgent]:
        out: dict[str, BlauAgent] = {}
        for c in contenders:
            spec = contender_specs[c.id] or score_spec
            out[c.id] = make_contender_agent(spec)
        return out

    contender_agents = build_contender_agents()

    # If starting fresh with no replay data, seed replay buffer with anchor games.
    if replay_x is None:
        t_seed = time.perf_counter()
        seed_matchups = []
        base_weights = {
            "anchor_l0": 0.05,
            "anchor_l1": 0.05,
            "anchor_l2": 0.15,
            "anchor_l3": 0.15,
            "anchor_prev_rollout": 0.25,
            "anchor_prev_adv": 0.35,
        }
        probs = np.array([base_weights.get(aid, 0.1) for aid in anchor_ids])
        probs /= probs.sum()
        for i in range(args.seed_games):
            n = PLAYER_COUNTS[i % len(PLAYER_COUNTS)]
            picks = rng.choice(anchor_ids, size=n, p=probs)
            seed_matchups.append([anchors[str(aid)] for aid in picks])
        _, _, feats, targets = play_matchups(
            seed_matchups,
            collect_features=True,
            num_threads=args.num_threads,
            collect_mid_round=args.direct_eval,
        )
        replay_x = np.asarray(feats, dtype=np.float64)
        replay_y = np.asarray(targets, dtype=np.float64)
        total_games += args.seed_games
        print(
            f"Seeded replay buffer with {len(replay_x)} samples from "
            f"{args.seed_games} anchor games in {time.perf_counter() - t_seed:.1f}s.",
            flush=True,
        )

    run_start = time.perf_counter()
    deadline = (
        run_start + args.duration_hours * 3600.0
        if args.duration_hours is not None
        else None
    )
    end_gen = (
        gen + args.generations if args.generations is not None else None
    )

    while not stop_requested:
        if end_gen is not None and gen >= end_gen:
            break
        if deadline is not None and time.perf_counter() >= deadline:
            break

        gen += 1
        gen_start = time.perf_counter()

        # 1. Train each active contender for N steps on the replay buffer.
        t_tr0 = time.perf_counter()
        train_metrics: dict[str, dict] = {}
        for c in contenders:
            is_init = contender_specs[c.id] is None
            steps = args.init_steps if is_init else args.train_steps
            spec_json, tr_rmse, va_rmse = train_for_steps(
                cfg=c,
                x=replay_x,
                y=replay_y,
                num_steps=steps,
                batch_size=args.batch_size,
                seed=c.seed + gen * 17,
                init_spec_json=contender_specs[c.id],
            )
            contender_specs[c.id] = spec_json
            contender_agents[c.id] = make_contender_agent(spec_json)
            atomic_write_text(ckpt_dir / f"{c.id}_latest.json", spec_json + "\n")
            train_metrics[c.id] = {
                "train_rmse": round(tr_rmse, 4),
                "val_rmse": round(va_rmse, 4),
                "steps": steps,
            }
        t_train = time.perf_counter() - t_tr0

        # 2. Play parallel arena matches and collect new training data.
        t_play0 = time.perf_counter()
        hof_ids = list(hof_agents.keys())
        seat_ids = sample_matchups(
            contender_ids, anchor_ids, hof_ids, args.games_per_gen, rng
        )
        all_agents = {**anchors, **contender_agents, **hof_agents}
        agent_matchups = [[all_agents[aid] for aid in seats] for seats in seat_ids]
        _, margins, feats, targets = play_matchups(
            agent_matchups,
            collect_features=True,
            num_threads=args.num_threads,
            collect_mid_round=args.direct_eval,
        )
        t_play = time.perf_counter() - t_play0
        total_games += len(seat_ids)

        # 3. Update Elo ratings from arena matches and pin anchor_l2 at 1500.
        for seats, game_margins in zip(seat_ids, margins):
            cur = [elos[aid] for aid in seats]
            deltas = update_elos(cur, game_margins, args.elo_k)
            for aid, d in zip(seats, deltas):
                elos[aid] += d
        recenter_elos(elos)

        # 4. Append new samples to rolling replay buffer.
        if feats:
            x_new = np.asarray(feats, dtype=np.float64)
            y_new = np.asarray(targets, dtype=np.float64)
            replay_x = np.concatenate([replay_x, x_new], axis=0)
            replay_y = np.concatenate([replay_y, y_new], axis=0)
            if len(replay_x) > args.max_replay_samples:
                replay_x = replay_x[-args.max_replay_samples :]
                replay_y = replay_y[-args.max_replay_samples :]

        # 5. Snapshot best checkpoints and update Hall of Fame.
        new_snapshots: list[str] = []
        for c in contenders:
            c_elo = elos[c.id]
            if gen >= 2 and c_elo > best_elos[c.id] + 5.0:
                best_elos[c.id] = c_elo
                snap_id = f"{c.id}_gen{gen:04d}"
                rel_path = f"checkpoints/{snap_id}.json"
                atomic_write_text(
                    state_dir / rel_path, contender_specs[c.id] + "\n"
                )
                hof.append(
                    {
                        "id": snap_id,
                        "contender": c.id,
                        "gen": gen,
                        "elo_at_save": round(c_elo, 2),
                        "path": rel_path,
                    }
                )
                elos[snap_id] = c_elo
                hof_agents[snap_id] = contender_agents[c.id]
                new_snapshots.append(snap_id)

        # Trim Hall of Fame to top-K by current Elo.
        if len(hof) > args.hof_size:
            hof.sort(key=lambda e: elos.get(e["id"], 0.0), reverse=True)
            dropped = hof[args.hof_size :]
            hof = hof[: args.hof_size]
            for d in dropped:
                hof_agents.pop(d["id"], None)

        elapsed_total = elapsed_prior + (time.perf_counter() - run_start)

        # 6. Append JSONL metadata and atomically persist state.
        record = {
            "gen": gen,
            "timestamp": time.time(),
            "elapsed_s": round(elapsed_total, 2),
            "total_games": total_games,
            "replay_size": int(len(replay_x)),
            "train_s": round(t_train, 2),
            "play_s": round(t_play, 2),
            "ratings": {k: round(v, 2) for k, v in elos.items()},
            "train_metrics": train_metrics,
            "new_snapshots": new_snapshots,
        }
        with history_file.open("a") as f:
            f.write(json.dumps(record) + "\n")

        state_blob = {
            "gen": gen,
            "total_games": total_games,
            "elapsed_s": elapsed_total,
            "contenders": [asdict(c) for c in contenders],
            "elos": elos,
            "best_elos": best_elos,
            "hof": hof,
        }
        atomic_write_text(state_file, json.dumps(state_blob, indent=2) + "\n")

        if gen % args.save_replay_every == 0 or stop_requested:
            tmp_npz = replay_file.with_name(replay_file.stem + "_tmp.npz")
            np.savez_compressed(tmp_npz, x=replay_x, y=replay_y)
            os.replace(tmp_npz, replay_file)

        # Print live leaderboard.
        board = sorted(
            [(elos[k], k) for k in contender_ids + anchor_ids], reverse=True
        )
        top_str = " | ".join(f"{k}:{e:.0f}" for e, k in board[:6])
        gen_s = time.perf_counter() - gen_start
        print(
            f"[gen {gen:04d} | {elapsed_total / 60:.1f}m | {total_games}g | "
            f"buf={len(replay_x)}] {top_str} "
            f"(tr={t_train:.1f}s play={t_play:.1f}s tot={gen_s:.1f}s)",
            flush=True,
        )

        if args.plot_every and gen % args.plot_every == 0:
            plot_history(state_dir, state_dir / "elo_progress.png", show=False)

    # Always save replay buffer on clean exit.
    tmp_npz = replay_file.with_name(replay_file.stem + "_tmp.npz")
    np.savez_compressed(tmp_npz, x=replay_x, y=replay_y)
    os.replace(tmp_npz, replay_file)
    print(f"Arena stopped cleanly at generation {gen}. State saved in {state_dir}.")


def plot_history(
    state_dir: Path,
    out_path: Path | None,
    show: bool,
    smooth: int | None = None,
) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history_file = state_dir / "history.jsonl"
    if not history_file.exists():
        raise FileNotFoundError(f"No history found at {history_file}")

    records = [
        json.loads(line)
        for line in history_file.read_text().splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError("history.jsonl is empty")

    gens = np.asarray([r["gen"] for r in records])
    contender_ids = list(records[-1]["train_metrics"].keys())
    anchor_ids = [
        k for k in records[-1]["ratings"].keys() if k.startswith("anchor_")
    ]

    window = (
        smooth
        if smooth is not None
        else max(1, min(100, len(records) // 25))
    )

    def rolling_mean(vals: list[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float64)
        if window <= 1 or len(arr) < window:
            return arr
        kernel = np.ones(window, dtype=np.float64) / window
        # Pad left edge so curves start at gen 1 without edge drop.
        padded = np.pad(arr, (window - 1, 0), mode="edge")
        return np.convolve(padded, kernel, mode="valid")

    fig, (ax_elo, ax_rmse) = plt.subplots(ncols=2, figsize=(15, 5.5))

    for cid in contender_ids:
        ys = [r["ratings"].get(cid, np.nan) for r in records]
        ax_elo.plot(gens, rolling_mean(ys), label=cid, linewidth=2.0)

    for aid in sorted(anchor_ids):
        ys = [r["ratings"].get(aid, np.nan) for r in records]
        ax_elo.plot(
            gens, rolling_mean(ys), label=aid, linestyle="--", alpha=0.8
        )

    smooth_label = f", {window}-gen rolling mean" if window > 1 else ""
    ax_elo.set_title(
        f"Arena Elo Progress (anchor_l2 = 1500{smooth_label})"
    )
    ax_elo.set_xlabel("Generation")
    ax_elo.set_ylabel("Elo Rating")
    ax_elo.grid(True, alpha=0.3)
    ax_elo.legend(fontsize=8, loc="lower right")

    for cid in contender_ids:
        ys = [
            r["train_metrics"].get(cid, {}).get("val_rmse", np.nan)
            for r in records
        ]
        ax_rmse.plot(gens, rolling_mean(ys), label=cid, linewidth=1.8)

    ax_rmse.set_title(f"Validation Margin RMSE ({window}-gen rolling mean)" if window > 1 else "Validation Margin RMSE")
    ax_rmse.set_xlabel("Generation")
    ax_rmse.set_ylabel("Val RMSE (score margin)")
    ax_rmse.grid(True, alpha=0.3)
    ax_rmse.legend(fontsize=8)

    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
        print(f"Saved Elo plot to {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    ap = ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run or resume the model arena")
    p_run.add_argument("--state_dir", type=Path, required=True)
    p_run.add_argument(
        "--generations",
        type=int,
        default=None,
        help="Max generations to run in this invocation (default: unlimited)",
    )
    p_run.add_argument(
        "--duration_hours",
        type=float,
        default=None,
        help="Stop cleanly after this many hours (default: unlimited)",
    )
    p_run.add_argument("--games_per_gen", type=int, default=300)
    p_run.add_argument("--seed_games", type=int, default=600)
    p_run.add_argument("--init_steps", type=int, default=800)
    p_run.add_argument("--train_steps", type=int, default=200)
    p_run.add_argument("--batch_size", type=int, default=256)
    p_run.add_argument("--max_replay_samples", type=int, default=200_000)
    p_run.add_argument("--hof_size", type=int, default=6)
    p_run.add_argument("--elo_k", type=float, default=8.0)
    p_run.add_argument("--num_branches", type=int, default=6)
    p_run.add_argument("--max_depth", type=int, default=1)
    p_run.add_argument(
        "--search_plies",
        type=int,
        default=None,
        help="Enable adversarial search (2p Alpha-Beta / 3-4p Max^n) with this many plies",
    )
    p_run.add_argument("--root_branches", type=int, default=None)
    p_run.add_argument("--two_player_plies", type=int, default=None)
    p_run.add_argument("--tactical_moves", action="store_true")
    p_run.add_argument(
        "--direct_eval",
        action="store_true",
        help="Evaluate mid-round leaves directly with ValueModel (no Greedy rollouts) and train on mid-round states",
    )
    p_run.add_argument(
        "--value_order_interior",
        action="store_true",
        help="Also rank interior-node moves directly with ValueModel (100%% Greedy-free)",
    )
    p_run.add_argument("--num_threads", type=int, default=None)
    p_run.add_argument("--save_replay_every", type=int, default=5)
    p_run.add_argument("--plot_every", type=int, default=5)
    p_run.add_argument("--seed", type=int, default=0)

    p_plot = sub.add_parser("plot", help="Plot Elo and RMSE curves")
    p_plot.add_argument("--state_dir", type=Path, required=True)
    p_plot.add_argument("--out", type=Path, default=None)
    p_plot.add_argument("--show", action="store_true")
    p_plot.add_argument(
        "--smooth",
        type=int,
        default=None,
        help="Rolling mean window in generations (default: auto)",
    )

    args = ap.parse_args()
    if args.cmd == "run":
        run_arena(args)
    else:
        out = args.out or (args.state_dir / "elo_progress.png")
        plot_history(args.state_dir, out, show=args.show, smooth=args.smooth)


if __name__ == "__main__":
    main()
