"""Pure-Raw Tri-Axial Gumbel AlphaZero training for Blau.

Rust (`src/agent/triaxial_net.rs`, `src/agent/mcts.rs`) handles all game logic, raw state
encoding, `f32` inference, and parallel multi-player Gumbel MCTS self-play;
Python (JAX + optax) handles neural network training and JSON weight export.

Pipeline:
  1. Optional warm-start bootstrap: supervised imitation of strong search agents
     (policy CE + multi-player win-prob CE + margin Huber + KataGo aux heads).
  2. Iterative Gumbel AlphaZero RL loop: parallel Rust Gumbel MCTS self-play ->
     train on rolling replay buffer with EMA weights -> evaluate head-to-head
     against `exp4` Tier 6 across 2p/3p/4p -> checkpoint & plot progress.
"""

from __future__ import annotations

import json
import os
import time
from argparse import ArgumentParser
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax

from blau import (
    ACTION_SPACE,
    RAW_STATE_DIM,
    BlauAgent,
    BlauState,
    collect_imitation_data,
    play_alphazero_selfplay,
    play_matchups,
    triaxial_eval_raw,
)

RAW_PLAYER_DIM = 60

_CELL_COLOR = np.array(
    [[(c + 5 - r) % 5 for c in range(5)] for r in range(5)], dtype=np.int32
)
CELL_COLOR_J = jnp.asarray(_CELL_COLOR)
_COLOR_CELLS = np.array(
    [[r * 5 + ((k + r) % 5) for r in range(5)] for k in range(5)],
    dtype=np.int32,
)
COLOR_CELLS_J = jnp.asarray(_COLOR_CELLS)
_COLOR_COLS = np.array(
    [[(k + r) % 5 for r in range(5)] for k in range(5)], dtype=np.int32
)
COLOR_COLS_J = jnp.asarray(_COLOR_COLS)


# -------------------- JAX TriAxial Policy+Value Network --------------------


def count_params(params) -> int:
    return sum(int(x.size) for x in jax.tree_util.tree_leaves(params))


def init_linear(key, d_in: int, d_out: int, scale: float | None = None):
    if scale is None:
        scale = np.sqrt(2.0 / d_in)
    return {
        "w": jax.random.normal(key, (d_in, d_out), dtype=jnp.float32) * scale,
        "b": jnp.zeros((d_out,), dtype=jnp.float32),
    }


def apply_linear(p, x):
    return x @ p["w"] + p["b"]


def init_ln(dim: int):
    return {
        "g": jnp.ones((dim,), dtype=jnp.float32),
        "b": jnp.zeros((dim,), dtype=jnp.float32),
    }


def apply_ln(p, x, eps: float = 1e-5):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return p["g"] * (x - mean) / jnp.sqrt(var + eps) + p["b"]


def init_triaxial_block(key, d_cell: int):
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    return {
        "ln1": init_ln(d_cell),
        "row_mix": jax.random.normal(k1, (5, 5), dtype=jnp.float32) * np.sqrt(1.0 / 5),
        "col_mix": jax.random.normal(k2, (5, 5), dtype=jnp.float32) * np.sqrt(1.0 / 5),
        "clr_mix": jax.random.normal(k3, (5, 5), dtype=jnp.float32) * np.sqrt(1.0 / 5),
        "mix_proj": init_linear(
            k4, 4 * d_cell, d_cell, scale=np.sqrt(1.0 / (4 * d_cell))
        ),
        "ln2": init_ln(d_cell),
        "ff1": init_linear(k5, d_cell, 2 * d_cell),
        "ff2": init_linear(
            jax.random.fold_in(k5, 1),
            2 * d_cell,
            d_cell,
            scale=np.sqrt(1.0 / (2 * d_cell)),
        ),
    }


def apply_triaxial_block(blk, h):
    B, P, _, _, D = h.shape
    x = apply_ln(blk["ln1"], h)
    r_msg = jnp.einsum("bpijd,jk->bpikd", x, blk["row_mix"])
    c_msg = jnp.einsum("bpijd,ik->bpkjd", x, blk["col_mix"])
    flat = x.reshape(B, P, 25, D)
    clr_cells = flat[:, :, COLOR_CELLS_J, :]  # (B, 4, 5 colors, 5 rows, D)
    clr_mixed = jnp.einsum("bpkrd,rq->bpkqd", clr_cells, blk["clr_mix"])
    row_idx = jnp.arange(5)[:, None]
    d_msg = clr_mixed[:, :, CELL_COLOR_J, row_idx, :]
    h = h + apply_linear(
        blk["mix_proj"], jnp.concatenate([x, r_msg, c_msg, d_msg], axis=-1)
    )
    h2 = apply_ln(blk["ln2"], h)
    return h + apply_linear(blk["ff2"], jax.nn.gelu(apply_linear(blk["ff1"], h2)))


def init_attn_block(key, d_model: int):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return {
        "ln1": init_ln(d_model),
        "qkv": init_linear(k1, d_model, 3 * d_model, scale=np.sqrt(1.0 / d_model)),
        "proj": init_linear(k2, d_model, d_model, scale=np.sqrt(1.0 / d_model)),
        "ln2": init_ln(d_model),
        "ff1": init_linear(k3, d_model, 2 * d_model),
        "ff2": init_linear(
            k4, 2 * d_model, d_model, scale=np.sqrt(1.0 / (2 * d_model))
        ),
    }


def apply_attn_block(blk, x, mask, num_heads: int = 4):
    B, T, D = x.shape
    Dh = D // num_heads
    h = apply_ln(blk["ln1"], x)
    qkv = apply_linear(blk["qkv"], h).reshape(B, T, 3, num_heads, Dh)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    logits = jnp.einsum("bthd,bshd->bhts", q, k) / np.sqrt(Dh)
    logits = jnp.where(mask[:, None, None, :] > 0.5, logits, -1e9)
    attn = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum("bhts,bshd->bthd", attn, v).reshape(B, T, D)
    x = x + apply_linear(blk["proj"], out)
    h2 = apply_ln(blk["ln2"], x)
    ff = apply_linear(blk["ff2"], jax.nn.gelu(apply_linear(blk["ff1"], h2)))
    return (x + ff) * mask[:, :, None]


def init_triaxial_pv_net(
    key,
    d_cell: int = 16,
    num_board_blocks: int = 2,
    d_model: int = 64,
    num_attn_layers: int = 2,
    d_fac: int = 48,
    d_pol: int = 24,
):
    keys = jax.random.split(key, 22)
    board_blocks = []
    bk = keys[2]
    for _ in range(num_board_blocks):
        bk, sk = jax.random.split(bk)
        board_blocks.append(init_triaxial_block(sk, d_cell))
    attn_blocks = []
    ak = keys[12]
    for _ in range(num_attn_layers):
        ak, sk = jax.random.split(ak)
        attn_blocks.append(init_attn_block(sk, d_model))

    head_in = 6 * d_model + 11
    return {
        "cell_in": init_linear(keys[0], 9, d_cell),
        "cell_pos": jax.random.normal(keys[1], (5, 5, d_cell), dtype=jnp.float32)
        * 0.05,
        "board_blocks": board_blocks,
        "board_ln": init_ln(d_cell),
        "board_flat_proj": init_linear(keys[3], 25 * d_cell, 64),
        "player_fuse": init_linear(keys[4], 64 + 2 * d_cell + 13, d_model),
        "player_val_head": init_linear(keys[5], d_model, 2),
        "fac1": init_linear(keys[6], 5, d_fac),
        "fac2": init_linear(keys[7], d_fac, d_fac),
        "center_enc": init_linear(keys[8], 6, d_fac),
        "table_proj": init_linear(keys[9], 2 * d_fac + 18, d_model),
        "slot_emb": jax.random.normal(keys[10], (4, d_model), dtype=jnp.float32) * 0.02,
        "fuse_tok": init_linear(keys[11], 2 * d_model + 2, d_model),
        "attn_blocks": attn_blocks,
        "head_ln": init_ln(head_in),
        "head1": init_linear(keys[13], head_in, d_model),
        "head2": init_linear(keys[14], d_model, 4),
        # Policy head
        "pol_src_proj": init_linear(keys[15], d_fac, d_pol),
        "pol_color_emb": jax.random.normal(keys[16], (5, d_pol), dtype=jnp.float32)
        * 0.05,
        "pol_cnt_emb": jax.random.normal(keys[17], (6, d_pol), dtype=jnp.float32)
        * 0.05,
        "pol_fit_proj": init_linear(keys[20], d_model, 4, scale=0.05),
        "pol_cell_proj": init_linear(keys[18], d_cell + d_model, d_pol),
        "pol_trash_proj": init_linear(keys[19], d_model + 5, d_pol),
        "pol_row_bias": jnp.zeros((6,), dtype=jnp.float32),
    }


def apply_triaxial_pv_net(params, x_raw, num_heads: int = 4):
    """Returns `(policy_logits[B,300], margins[B,4], win_logits[B,4], rdelta[B,4], bonus[B,4])`."""
    B = x_raw.shape[0]
    players = x_raw[:, : 4 * RAW_PLAYER_DIM].reshape(B, 4, RAW_PLAYER_DIM)
    present = players[:, :, 0]  # (B, 4)
    walls = players[:, :, 1:26].reshape(B, 4, 5, 5)
    working = players[:, :, 26:56].reshape(B, 4, 5, 6)
    w_color = working[:, :, :, :5]
    w_fill = working[:, :, :, 5]

    row_idx = jnp.arange(5)[:, None]
    w_match = w_color[:, :, row_idx, CELL_COLOR_J]
    w_fill_cell = w_match * w_fill[:, :, :, None]
    w_full_cell = (w_fill_cell > 0.99).astype(jnp.float32)
    row_empty_grid = jnp.broadcast_to(
        (w_fill < 1e-5).astype(jnp.float32)[:, :, :, None], (B, 4, 5, 5)
    )
    row_sizes = jnp.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=jnp.float32) / 5.0
    row_rem_grid = jnp.broadcast_to(
        ((1.0 - w_fill) * row_sizes[None, None, :])[:, :, :, None],
        (B, 4, 5, 5),
    )

    fac_start = 4 * RAW_PLAYER_DIM
    facs = x_raw[:, fac_start : fac_start + 45].reshape(B, 9, 5)
    center_cnt = x_raw[:, fac_start + 45 : fac_start + 50]
    bag_cnt = x_raw[:, fac_start + 51 : fac_start + 56]
    lid_cnt = x_raw[:, fac_start + 56 : fac_start + 61]
    table_by_color = (jnp.sum(facs, axis=1) * 4.0 + center_cnt * 10.0) / 10.0

    t_grid = jnp.broadcast_to(table_by_color[:, None, CELL_COLOR_J], (B, 4, 5, 5))
    c_grid = jnp.broadcast_to(center_cnt[:, None, CELL_COLOR_J], (B, 4, 5, 5))
    b_grid = jnp.broadcast_to(bag_cnt[:, None, CELL_COLOR_J], (B, 4, 5, 5))
    l_grid = jnp.broadcast_to(lid_cnt[:, None, CELL_COLOR_J], (B, 4, 5, 5))

    cell_feats = jnp.stack(
        [
            walls,
            w_fill_cell,
            w_full_cell,
            row_empty_grid,
            row_rem_grid,
            t_grid,
            c_grid,
            b_grid,
            l_grid,
        ],
        axis=-1,
    )
    h = (
        apply_linear(params["cell_in"], cell_feats)
        + params["cell_pos"][None, None, :, :, :]
    )
    for blk in params["board_blocks"]:
        h = apply_triaxial_block(blk, h)
    h = apply_ln(params["board_ln"], h)  # (B, 4, 5, 5, d_cell)
    h_me = h[:, 0, :, :, :]  # (B, 5, 5, d_cell)

    d_cell = h.shape[-1]
    b_proj = jax.nn.gelu(
        apply_linear(params["board_flat_proj"], h.reshape(B, 4, 25 * d_cell))
    )
    b_sum = jnp.sum(h, axis=(2, 3)) / 5.0
    b_max = jnp.max(h, axis=(2, 3))

    floor_raw = players[:, :, 56]
    floor_idx = jnp.clip(jnp.round(floor_raw * 7.0).astype(jnp.int32), 0, 7)
    floor_oh = jax.nn.one_hot(floor_idx, 8, dtype=jnp.float32)
    raw_score = players[:, :, 57]
    p_scalars = jnp.concatenate(
        [players[:, :, 0:1], players[:, :, 56:60], floor_oh], axis=-1
    )
    p_tok = (
        jax.nn.gelu(
            apply_linear(
                params["player_fuse"],
                jnp.concatenate([b_proj, b_sum, b_max, p_scalars], axis=-1),
            )
        )
        * present[:, :, None]
    )
    p_vals = apply_linear(params["player_val_head"], p_tok)
    p_strength = raw_score * 100.0 + p_vals[:, :, 0]

    # Table DeepSets + Center Encoder
    center_h = jax.nn.gelu(
        apply_linear(params["center_enc"], x_raw[:, fac_start + 45 : fac_start + 51])
    )  # (B, d_fac)
    fac_mask = (jnp.sum(facs, axis=-1, keepdims=True) > 1e-6).astype(jnp.float32)
    f_h = jax.nn.gelu(apply_linear(params["fac1"], facs))
    f_h = jax.nn.gelu(apply_linear(params["fac2"], f_h)) * fac_mask  # (B, 9, d_fac)
    f_sum = jnp.sum(f_h, axis=1) / 4.0
    f_max = jnp.maximum(
        jnp.max(jnp.where(fac_mask > 0.5, f_h, 0.0), axis=1), 0.0
    )
    table_tail = x_raw[:, fac_start + 45 :]
    table_emb = jax.nn.gelu(
        apply_linear(
            params["table_proj"],
            jnp.concatenate([f_sum, f_max, table_tail], axis=-1),
        )
    )

    # Cross-Player Attention
    table_tiled = jnp.broadcast_to(table_emb[:, None, :], p_tok.shape)
    tok = (
        jax.nn.gelu(
            apply_linear(
                params["fuse_tok"],
                jnp.concatenate([p_tok, table_tiled, p_vals], axis=-1),
            )
        )
        + params["slot_emb"][None, :, :]
    ) * present[:, :, None]
    for blk in params["attn_blocks"]:
        tok = apply_attn_block(blk, tok, present, num_heads=num_heads)

    # Shared Multi-Player Competitive Value Head applied to ALL 4 slots!
    # opp_mask[b, p, j] = 1 iff j != p and present[b, j] == 1
    not_self = 1.0 - jnp.eye(4, dtype=jnp.float32)[None, :, :]  # (1, 4, 4)
    opp_m = not_self * present[:, None, :]  # (B, 4, 4)
    opp_cnt = jnp.maximum(jnp.sum(opp_m, axis=2, keepdims=True), 1.0)  # (B, 4, 1)

    tok_j = tok[:, None, :, :]  # (B, 1, 4, D)
    opp_mean = jnp.sum(tok_j * opp_m[:, :, :, None], axis=2) / opp_cnt  # (B, 4, D)
    opp_max = jnp.max(
        jnp.where(opp_m[:, :, :, None] > 0.5, tok_j, -1e9), axis=2
    )  # (B, 4, D)

    s_j = p_strength[:, None, :]  # (B, 1, 4)
    max_opp_s = jnp.max(jnp.where(opp_m > 0.5, s_j, -1e9), axis=2)  # (B, 4)
    mean_opp_s = jnp.sum(s_j * opp_m, axis=2) / opp_cnt[:, :, 0]  # (B, 4)

    rs_j = raw_score[:, None, :]
    max_opp_rs = jnp.max(jnp.where(opp_m > 0.5, rs_j, -1e9), axis=2)
    mean_opp_rs = jnp.sum(rs_j * opp_m, axis=2) / opp_cnt[:, :, 0]

    me_s_n = p_strength / 50.0
    max_opp_s_n = max_opp_s / 50.0
    mean_opp_s_n = mean_opp_s / 50.0
    scalar_comp = jnp.stack(
        [
            me_s_n,
            max_opp_s_n,
            me_s_n - max_opp_s_n,
            mean_opp_s_n,
            me_s_n - mean_opp_s_n,
            max_opp_s_n - mean_opp_s_n,
            raw_score,
            max_opp_rs,
            raw_score - max_opp_rs,
            mean_opp_rs,
            raw_score - mean_opp_rs,
        ],
        axis=-1,
    )  # (B, 4, 11)

    head_in = jnp.concatenate(
        [
            tok,
            opp_max,
            tok - opp_max,
            opp_mean,
            tok - opp_mean,
            jnp.broadcast_to(table_emb[:, None, :], tok.shape),
            scalar_comp,
        ],
        axis=-1,
    )  # (B, 4, 6*D + 11)
    head_h = jax.nn.gelu(
        apply_linear(params["head1"], apply_ln(params["head_ln"], head_in))
    )
    head_out = apply_linear(params["head2"], head_h)  # (B, 4, 4)
    margins = head_out[:, :, 0] + (p_strength - max_opp_s)
    win_logits = head_out[:, :, 1]
    rdelta_pred = head_out[:, :, 2]
    bonus_pred = head_out[:, :, 3]

    # Bilinear Policy Head (300 logits for slot 0)
    src_h = jnp.concatenate([center_h[:, None, :], f_h], axis=1)  # (B, 10, d_fac)
    src_base = apply_linear(params["pol_src_proj"], src_h)  # (B, 10, d_pol)
    # Exact unified tile count across center (/10) and factories (/4) -> bucket 0..5
    src_raw_cnt = jnp.round(
        jnp.concatenate([center_cnt[:, None, :] * 10.0, facs * 4.0], axis=1)
    )  # (B, 10, 5)
    cnt_bucket = jnp.clip(src_raw_cnt.astype(jnp.int32), 0, 5)
    cnt_emb = params["pol_cnt_emb"][cnt_bucket]  # (B, 10, 5, d_pol)
    K = jax.nn.gelu(
        src_base[:, :, None, :] + params["pol_color_emb"][None, None, :, :] + cnt_emb
    )  # (B, 10, 5, d_pol)

    # Destination queries Q[b, c, r, d_pol]
    me_tok = tok[:, 0, :]  # (B, d_model)
    r_grid = jnp.broadcast_to(jnp.arange(5)[None, :], (5, 5))
    h_me_by_cr = h_me[:, r_grid, COLOR_COLS_J, :]  # (B, 5 colors, 5 rows, d_cell)
    me_tok_cr = jnp.broadcast_to(me_tok[:, None, None, :], (B, 5, 5, me_tok.shape[-1]))
    q_rows = jax.nn.gelu(
        apply_linear(
            params["pol_cell_proj"],
            jnp.concatenate([h_me_by_cr, me_tok_cr], axis=-1),
        )
    )  # (B, 5, 5, d_pol)
    eye5 = jnp.broadcast_to(jnp.eye(5, dtype=jnp.float32)[None, :, :], (B, 5, 5))
    me_tok_c = jnp.broadcast_to(me_tok[:, None, :], (B, 5, me_tok.shape[-1]))
    q_trash = jax.nn.gelu(
        apply_linear(
            params["pol_trash_proj"], jnp.concatenate([me_tok_c, eye5], axis=-1)
        )
    )[:, :, None, :]  # (B, 5, 1, d_pol)
    Q = jnp.concatenate([q_rows, q_trash], axis=2)  # (B, 5, 6, d_pol)

    # Context-conditioned exact-fit / underfill / overflow / start-grab bonus (100% raw geometry)
    me_row_rem = jnp.round(
        (1.0 - w_fill[:, 0, :])
        * jnp.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=jnp.float32)[None, :]
    )  # (B, 5)
    diff = src_raw_cnt[:, :, :, None] - me_row_rem[:, None, None, :]  # (B, 10, 5, 5)
    exact_5 = ((jnp.abs(diff) < 0.5) & (src_raw_cnt[:, :, :, None] > 0.5)).astype(
        jnp.float32
    )
    under_5 = jnp.maximum(-diff, 0.0) / 5.0
    over_5 = jnp.maximum(diff, 0.0) / 5.0
    zeros_1 = jnp.zeros((B, 10, 5, 1), dtype=jnp.float32)
    over_trash = src_raw_cnt[:, :, :, None] / 5.0
    exact_6 = jnp.concatenate([exact_5, zeros_1], axis=3)
    under_6 = jnp.concatenate([under_5, zeros_1], axis=3)
    over_6 = jnp.concatenate([over_5, over_trash], axis=3)
    center_has_start = x_raw[:, fac_start + 50]
    is_center = jnp.zeros((10,), dtype=jnp.float32).at[0].set(1.0)
    start_grab = jnp.broadcast_to(
        center_has_start[:, None, None, None] * is_center[None, :, None, None],
        (B, 10, 5, 6),
    )
    fit_feats = jnp.stack([exact_6, under_6, over_6, start_grab], axis=-1)
    fit_w = apply_linear(params["pol_fit_proj"], me_tok)  # (B, 4)
    fit_bonus = jnp.einsum("bf,bscrf->bscr", fit_w, fit_feats)

    d_pol = K.shape[-1]
    logits = (
        jnp.einsum("bscd,bcrd->bscr", K, Q) / np.sqrt(d_pol)
        + params["pol_row_bias"][None, None, None, :]
        + fit_bonus
    ).reshape(B, ACTION_SPACE)
    return logits, margins, win_logits, rdelta_pred, bonus_pred


# -------------------- JSON Export to Rust TriAxialNet --------------------


def _export_linear(p) -> dict:
    w = np.asarray(p["w"], dtype=np.float32).T.copy()  # (out_dim, in_dim)
    b = np.asarray(p["b"], dtype=np.float32).copy()
    return {
        "in_dim": int(w.shape[1]),
        "w": w.ravel().tolist(),
        "b": b.tolist(),
    }


def _export_ln(p) -> dict:
    return {
        "g": np.asarray(p["g"], dtype=np.float32).tolist(),
        "b": np.asarray(p["b"], dtype=np.float32).tolist(),
    }


def export_triaxial_json(params, num_heads: int = 4) -> str:
    d_cell = int(params["cell_pos"].shape[-1])
    d_model = int(params["slot_emb"].shape[-1])
    d_fac = int(params["fac2"]["b"].shape[0])
    d_pol = int(params["pol_cnt_emb"].shape[-1])
    spec = {
        "d_cell": d_cell,
        "d_model": d_model,
        "d_fac": d_fac,
        "d_pol": d_pol,
        "num_heads": num_heads,
        "cell_in": _export_linear(params["cell_in"]),
        "cell_pos": np.asarray(params["cell_pos"], dtype=np.float32).ravel().tolist(),
        "board_blocks": [
            {
                "ln1": _export_ln(b["ln1"]),
                "row_mix": np.asarray(b["row_mix"], dtype=np.float32).ravel().tolist(),
                "col_mix": np.asarray(b["col_mix"], dtype=np.float32).ravel().tolist(),
                "clr_mix": np.asarray(b["clr_mix"], dtype=np.float32).ravel().tolist(),
                "mix_proj": _export_linear(b["mix_proj"]),
                "ln2": _export_ln(b["ln2"]),
                "ff1": _export_linear(b["ff1"]),
                "ff2": _export_linear(b["ff2"]),
            }
            for b in params["board_blocks"]
        ],
        "board_ln": _export_ln(params["board_ln"]),
        "board_flat_proj": _export_linear(params["board_flat_proj"]),
        "player_fuse": _export_linear(params["player_fuse"]),
        "player_val_head": _export_linear(params["player_val_head"]),
        "fac1": _export_linear(params["fac1"]),
        "fac2": _export_linear(params["fac2"]),
        "center_enc": _export_linear(params["center_enc"]),
        "table_proj": _export_linear(params["table_proj"]),
        "slot_emb": np.asarray(params["slot_emb"], dtype=np.float32).ravel().tolist(),
        "fuse_tok": _export_linear(params["fuse_tok"]),
        "attn_blocks": [
            {
                "ln1": _export_ln(b["ln1"]),
                "qkv": _export_linear(b["qkv"]),
                "proj": _export_linear(b["proj"]),
                "ln2": _export_ln(b["ln2"]),
                "ff1": _export_linear(b["ff1"]),
                "ff2": _export_linear(b["ff2"]),
            }
            for b in params["attn_blocks"]
        ],
        "head_ln": _export_ln(params["head_ln"]),
        "head1": _export_linear(params["head1"]),
        "head2": _export_linear(params["head2"]),
        "pol_src_proj": _export_linear(params["pol_src_proj"]),
        "pol_color_emb": np.asarray(params["pol_color_emb"], dtype=np.float32)
        .ravel()
        .tolist(),
        "pol_cnt_emb": np.asarray(params["pol_cnt_emb"], dtype=np.float32)
        .ravel()
        .tolist(),
        "pol_fit_proj": _export_linear(params["pol_fit_proj"]),
        "pol_cell_proj": _export_linear(params["pol_cell_proj"]),
        "pol_trash_proj": _export_linear(params["pol_trash_proj"]),
        "pol_row_bias": np.asarray(params["pol_row_bias"], dtype=np.float32)
        .ravel()
        .tolist(),
    }
    return json.dumps(spec)


def _import_linear(d: dict) -> dict:
    in_dim = int(d["in_dim"])
    b = np.asarray(d["b"], dtype=np.float32)
    out_dim = len(b)
    w = np.asarray(d["w"], dtype=np.float32).reshape(out_dim, in_dim).T.copy()
    return {"w": jnp.asarray(w), "b": jnp.asarray(b)}


def _import_ln(d: dict) -> dict:
    return {
        "g": jnp.asarray(np.asarray(d["g"], dtype=np.float32)),
        "b": jnp.asarray(np.asarray(d["b"], dtype=np.float32)),
    }


def import_triaxial_json(spec_json: str) -> dict:
    s = json.loads(spec_json)
    d_cell = int(s["d_cell"])
    d_model = int(s["d_model"])
    d_pol = int(s["d_pol"])
    return {
        "cell_in": _import_linear(s["cell_in"]),
        "cell_pos": jnp.asarray(
            np.asarray(s["cell_pos"], dtype=np.float32).reshape(5, 5, d_cell)
        ),
        "board_blocks": [
            {
                "ln1": _import_ln(b["ln1"]),
                "row_mix": jnp.asarray(
                    np.asarray(b["row_mix"], dtype=np.float32).reshape(5, 5)
                ),
                "col_mix": jnp.asarray(
                    np.asarray(b["col_mix"], dtype=np.float32).reshape(5, 5)
                ),
                "clr_mix": jnp.asarray(
                    np.asarray(b["clr_mix"], dtype=np.float32).reshape(5, 5)
                ),
                "mix_proj": _import_linear(b["mix_proj"]),
                "ln2": _import_ln(b["ln2"]),
                "ff1": _import_linear(b["ff1"]),
                "ff2": _import_linear(b["ff2"]),
            }
            for b in s["board_blocks"]
        ],
        "board_ln": _import_ln(s["board_ln"]),
        "board_flat_proj": _import_linear(s["board_flat_proj"]),
        "player_fuse": _import_linear(s["player_fuse"]),
        "player_val_head": _import_linear(s["player_val_head"]),
        "fac1": _import_linear(s["fac1"]),
        "fac2": _import_linear(s["fac2"]),
        "center_enc": _import_linear(s["center_enc"]),
        "table_proj": _import_linear(s["table_proj"]),
        "slot_emb": jnp.asarray(
            np.asarray(s["slot_emb"], dtype=np.float32).reshape(4, d_model)
        ),
        "fuse_tok": _import_linear(s["fuse_tok"]),
        "attn_blocks": [
            {
                "ln1": _import_ln(b["ln1"]),
                "qkv": _import_linear(b["qkv"]),
                "proj": _import_linear(b["proj"]),
                "ln2": _import_ln(b["ln2"]),
                "ff1": _import_linear(b["ff1"]),
                "ff2": _import_linear(b["ff2"]),
            }
            for b in s["attn_blocks"]
        ],
        "head_ln": _import_ln(s["head_ln"]),
        "head1": _import_linear(s["head1"]),
        "head2": _import_linear(s["head2"]),
        "pol_src_proj": _import_linear(s["pol_src_proj"]),
        "pol_color_emb": jnp.asarray(
            np.asarray(s["pol_color_emb"], dtype=np.float32).reshape(5, d_pol)
        ),
        "pol_cnt_emb": jnp.asarray(
            np.asarray(s["pol_cnt_emb"], dtype=np.float32).reshape(6, d_pol)
        ),
        "pol_fit_proj": _import_linear(s["pol_fit_proj"]),
        "pol_cell_proj": _import_linear(s["pol_cell_proj"]),
        "pol_trash_proj": _import_linear(s["pol_trash_proj"]),
        "pol_row_bias": jnp.asarray(
            np.asarray(s["pol_row_bias"], dtype=np.float32).reshape(6)
        ),
    }


def save_progress_plot(log_path: Path, out_png: Path, eval_sims: int) -> None:
    if not log_path.exists():
        return
    recs = [
        json.loads(line)
        for line in log_path.read_text().splitlines()
        if line.strip() and "wr_2p" in json.loads(line)
    ]
    if len(recs) < 2:
        return
    xs = [r["iter"] for r in recs]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax1.plot(
        xs, [r["wr_2p"] * 100 for r in recs], marker="o", label="2p WR (50% parity)"
    )
    ax1.plot(
        xs, [r["wr_3p"] * 100 for r in recs], marker="s", label="3p WR (33.3% parity)"
    )
    ax1.plot(
        xs, [r["wr_4p"] * 100 for r in recs], marker="^", label="4p WR (25% parity)"
    )
    ax1.axhline(50.0, ls="--", color="C0", alpha=0.3)
    ax1.axhline(33.3, ls="--", color="C1", alpha=0.3)
    ax1.axhline(25.0, ls="--", color="C2", alpha=0.3)
    ax1.set_title(f"Pure-Raw Tri-Axial AlphaZero ({eval_sims} sims) vs Tier 6")
    ax1.set_xlabel("RL Iteration (0 = bootstrap)")
    ax1.set_ylabel("Win Rate vs Tier 6 (%)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(xs, [r["mg_2p"] for r in recs], marker="o", label="2p Margin")
    ax2.plot(xs, [r["mg_3p"] for r in recs], marker="s", label="3p Margin")
    ax2.plot(xs, [r["mg_4p"] for r in recs], marker="^", label="4p Margin")
    ax2.axhline(0.0, ls="--", color="black", alpha=0.35)
    ax2.set_title("Mean Score Margin vs exp4 Tier 6")
    ax2.set_xlabel("RL Iteration (0 = bootstrap)")
    ax2.set_ylabel("Mean Margin (pts)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# -------------------- Parity & Latency Verification --------------------


def compute_az_loss(p, x_raw, legal, pi_t, win_t, mg_t, rd_t, bon_t):
    logits, margins, win_logits, rd_p, bon_p = apply_triaxial_pv_net(p, x_raw)
    present = x_raw[:, : 4 * RAW_PLAYER_DIM].reshape(-1, 4, RAW_PLAYER_DIM)[
        :, :, 0
    ]  # (B, 4)
    n_active = jnp.maximum(jnp.sum(present, axis=-1), 1.0)

    # Mask out value-only post-round samples (legal_mask all zeros) from policy & round-delta losses.
    has_pol = (jnp.sum(legal, axis=-1) > 0.5).astype(jnp.float32)  # (B,)
    pol_denom = jnp.maximum(jnp.sum(has_pol), 1.0)

    # 1. Policy cross-entropy over legal actions
    masked_logits = jnp.where(legal > 0.5, logits, -1e9)
    log_probs = jax.nn.log_softmax(masked_logits, axis=-1)
    pol_ce_ex = -jnp.sum(
        pi_t * jnp.where(legal > 0.5, log_probs, 0.0), axis=-1
    )
    loss_pol = jnp.sum(pol_ce_ex * has_pol) / pol_denom

    # 2. Multi-player winner distribution cross-entropy (active players)
    masked_wl = jnp.where(present > 0.5, win_logits, -1e9)
    log_wp = jax.nn.log_softmax(masked_wl, axis=-1)
    loss_win = -jnp.mean(
        jnp.sum(win_t * jnp.where(present > 0.5, log_wp, 0.0), axis=-1)
    )

    # 3. Multi-player margin Huber loss (scaled by /10 so balanced with CE losses)
    mg_err = optax.huber_loss(margins, mg_t, delta=10.0) * present
    loss_mg = jnp.mean(jnp.sum(mg_err, axis=-1) / n_active)

    # 4. KataGo auxiliary heads (round delta on mid-round turns + final bonuses on all states)
    rd_err = optax.huber_loss(rd_p, rd_t, delta=8.0) * present
    loss_rd = jnp.sum((jnp.sum(rd_err, axis=-1) / n_active) * has_pol) / pol_denom
    bon_err = optax.huber_loss(bon_p, bon_t, delta=8.0) * present
    loss_bon = jnp.mean(jnp.sum(bon_err, axis=-1) / n_active)

    total = (
        loss_pol
        + 1.5 * loss_win
        + 0.15 * loss_mg
        + 0.04 * loss_rd
        + 0.04 * loss_bon
    )
    # Top-1 policy accuracy (mid-round states only) & margin RMSE for logging
    pred_a = jnp.argmax(masked_logits, axis=-1)
    targ_a = jnp.argmax(pi_t, axis=-1)
    top1 = jnp.sum((pred_a == targ_a).astype(jnp.float32) * has_pol) / pol_denom
    mg_rmse = jnp.sqrt(
        jnp.sum(((margins - mg_t) ** 2) * present)
        / jnp.maximum(jnp.sum(present), 1.0)
    )
    return total, (loss_pol, loss_win, mg_rmse, top1)


def verify_rust_jax_parity() -> None:
    print("Verifying exact Rust <-> JAX numerical parity & gradients...", flush=True)
    params = init_triaxial_pv_net(jax.random.PRNGKey(42))
    print(f"TriAxialPolicyValueNet params: {count_params(params):,}")
    spec_json = export_triaxial_json(params)
    print(f"Exported JSON size: {len(spec_json) / 1024:.1f} KB")

    # Verify lossless JAX <-> JSON round-trip
    rt_params = import_triaxial_json(spec_json)
    max_rt_err = max(
        float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        for a, b in zip(
            jax.tree_util.tree_leaves(params),
            jax.tree_util.tree_leaves(rt_params),
        )
    )
    assert max_rt_err == 0.0, f"JSON round-trip drift: {max_rt_err}"

    # Collect real 2p/3p/4p games and explicitly include full-factory, mid-round, and post-round states.
    agents = [BlauAgent(0)] * 4
    ms = [agents[:2], agents[:3], agents[:4], agents[:2], agents[:3], agents[:4]]
    batch = unpack_az_batch(collect_imitation_data(ms))
    x_all = batch["x_raw"]
    legal_sum = batch["legal"].sum(axis=-1)
    n_all = batch["n"]

    fac_start = 4 * RAW_PLAYER_DIM
    fac_tiles = np.round(x_all[:, fac_start : fac_start + 45].sum(axis=-1) * 4.0)
    center_tiles = np.round(x_all[:, fac_start + 45 : fac_start + 50].sum(axis=-1) * 10.0)
    full_fac_mask = (legal_sum > 0.5) & (center_tiles == 0) & (fac_tiles == (2 * n_all + 1) * 4)
    post_mask = legal_sum == 0.0
    mid_mask = (legal_sum > 0.5) & (~full_fac_mask)

    full_4p_idx = np.where(full_fac_mask & (n_all == 4))[0]
    full_23_idx = np.where(full_fac_mask & (n_all < 4))[0]
    mid_idx = np.where(mid_mask)[0]
    post_idx = np.where(post_mask)[0]
    assert len(full_4p_idx) >= 2, f"Expected 4p 9-factory states, got {len(full_4p_idx)}"
    assert len(full_23_idx) >= 4, f"Expected 2p/3p full-factory states, got {len(full_23_idx)}"
    assert len(mid_idx) >= 12, f"Expected mid-round states, got {len(mid_idx)}"
    assert len(post_idx) >= 6, f"Expected post-round states, got {len(post_idx)}"
    assert np.all(x_all[post_idx, fac_start : fac_start + 51] == 0.0)
    assert np.all(x_all[post_idx, 58] == 1.0), "Post-round states must rotate to start player"

    sel = np.concatenate(
        [full_4p_idx[:6], full_23_idx[:6], mid_idx[:12], post_idx[:12]]
    )
    x_raw = x_all[sel]

    # JAX forward
    j_logits, j_margins, j_wlogits, _, _ = apply_triaxial_pv_net(
        params, jnp.asarray(x_raw)
    )
    present = jnp.asarray(x_raw)[:, : 4 * RAW_PLAYER_DIM].reshape(
        -1, 4, RAW_PLAYER_DIM
    )[:, :, 0]
    j_wprobs = jax.nn.softmax(jnp.where(present > 0.5, j_wlogits, -1e9), axis=-1)

    # Rust forward
    r_logits, r_wprobs, r_margins = triaxial_eval_raw(spec_json, x_raw.ravel().tolist())
    r_logits = np.asarray(r_logits, dtype=np.float32).reshape(-1, ACTION_SPACE)
    r_wprobs = np.asarray(r_wprobs, dtype=np.float32).reshape(-1, 4)
    r_margins = np.asarray(r_margins, dtype=np.float32).reshape(-1, 4)

    max_pol_err = float(np.max(np.abs(np.asarray(j_logits) - r_logits)))
    active_m = np.asarray(present) > 0.5
    max_wp_err = float(
        np.max(np.abs(np.asarray(j_wprobs)[active_m] - r_wprobs[active_m]))
    )
    max_mg_err = float(
        np.max(np.abs(np.asarray(j_margins)[active_m] - r_margins[active_m]))
    )
    print(
        f"Max abs diff (Rust vs JAX) across {len(x_raw)} states "
        f"({min(6, len(full_4p_idx))} full-4p, {min(6, len(full_23_idx))} full-2p/3p, "
        f"{min(12, len(mid_idx))} mid-round, {min(12, len(post_idx))} post-round):\n"
        f"  policy_logits: {max_pol_err:.2e}\n"
        f"  win_probs:     {max_wp_err:.2e}\n"
        f"  margins:       {max_mg_err:.2e}"
    )
    assert max_pol_err < 1e-4, f"Policy mismatch: {max_pol_err}"
    assert max_wp_err < 1e-4, f"Win prob mismatch: {max_wp_err}"
    assert max_mg_err < 1e-3, f"Margin mismatch: {max_mg_err}"

    # Verify exact zero policy gradients on value-only (all post-round) batches!
    val_only_idx = post_idx[:16]
    (v_loss, v_mets), v_grads = jax.value_and_grad(compute_az_loss, has_aux=True)(
        params,
        jnp.asarray(batch["x_raw"][val_only_idx]),
        jnp.asarray(batch["legal"][val_only_idx]),
        jnp.asarray(batch["pi"][val_only_idx]),
        jnp.asarray(batch["win"][val_only_idx]),
        jnp.asarray(batch["margin"][val_only_idx]),
        jnp.asarray(batch["rdelta"][val_only_idx]),
        jnp.asarray(batch["bonus"][val_only_idx]),
    )
    assert np.isfinite(float(v_loss)), f"Non-finite value-only loss: {v_loss}"
    assert float(v_mets[0]) == 0.0 and float(v_mets[3]) == 0.0
    policy_only_keys = [
        "pol_src_proj",
        "pol_color_emb",
        "pol_cnt_emb",
        "pol_fit_proj",
        "pol_cell_proj",
        "pol_trash_proj",
        "pol_row_bias",
        "center_enc",
    ]
    for key in policy_only_keys:
        for leaf in jax.tree_util.tree_leaves(v_grads[key]):
            arr = np.asarray(leaf)
            assert np.all(np.isfinite(arr)), f"Non-finite grad in {key}"
            assert float(np.max(np.abs(arr))) == 0.0, (
                f"Expected exact 0 policy grad in {key} on value-only batch, got {np.max(np.abs(arr))}"
            )
    for key in ("head_ln", "head1", "head2"):
        g_norm = max(
            float(np.max(np.abs(np.asarray(leaf))))
            for leaf in jax.tree_util.tree_leaves(v_grads[key])
        )
        assert np.isfinite(g_norm) and g_norm > 0.0, (
            f"Expected finite non-zero value grad in {key}, got {g_norm}"
        )
    print("PARITY + ZERO-POLICY-GRADIENT CHECKS PASSED!", flush=True)

    # Measure single-threaded latency of TriAxial eval and MCTS(32) / MCTS(64)
    t0 = time.perf_counter()
    _ = triaxial_eval_raw(spec_json, np.tile(x_raw, (20, 1)).ravel().tolist())
    us_eval = 1e6 * (time.perf_counter() - t0) / (20 * len(x_raw))
    print(f"Single-thread Rust TriAxialNet eval: {us_eval:.1f} us/state")

    t0 = time.perf_counter()
    sp = play_alphazero_selfplay(spec_json, num_games=48, num_sims=32)
    dt = time.perf_counter() - t0
    print(
        f"Parallel Gumbel MCTS self-play (32 sims, 8 cores): "
        f"48 games ({len(sp[0])} turns) in {dt:.2f}s ({48 / dt:.1f} games/s)"
    )


# -------------------- Training & Evaluation Helpers --------------------


def unpack_az_batch(raw_tuple) -> dict[str, np.ndarray]:
    n_p, raw_f, leg_f, pi_f, win_f, mg_f, rd_f, bon_f = raw_tuple
    n_arr = np.frombuffer(n_p, dtype=np.uint8).copy()
    k = len(n_arr)
    return {
        "n": n_arr,
        "x_raw": np.asarray(raw_f, dtype=np.float32).reshape(k, RAW_STATE_DIM),
        "legal": np.asarray(leg_f, dtype=np.float32).reshape(k, ACTION_SPACE),
        "pi": np.asarray(pi_f, dtype=np.float32).reshape(k, ACTION_SPACE),
        "win": np.asarray(win_f, dtype=np.float32).reshape(k, 4),
        "margin": np.asarray(mg_f, dtype=np.float32).reshape(k, 4),
        "rdelta": np.asarray(rd_f, dtype=np.float32).reshape(k, 4),
        "bonus": np.asarray(bon_f, dtype=np.float32).reshape(k, 4),
    }


def eval_vs_tier6(spec_json: str, num_sims: int = 64, games_per_n: int = 60) -> dict:
    az = BlauAgent.from_triaxial_json(spec_json, num_sims=num_sims)
    t6 = BlauAgent(6)
    out = {}
    t0 = time.perf_counter()
    for n in (2, 3, 4):
        matchups, az_seats = [], []
        for i in range(games_per_n):
            seat = i % n
            seats = [t6] * n
            seats[seat] = az
            matchups.append(seats)
            az_seats.append(seat)
        _, mgs = play_matchups(matchups)
        ms = np.array(
            [m[s] for m, s in zip(mgs, az_seats, strict=True)], dtype=np.float64
        )
        wr = float((np.sum(ms > 0) + 0.5 * np.sum(ms == 0)) / len(ms))
        out[f"wr_{n}p"] = wr
        out[f"mg_{n}p"] = float(np.mean(ms))
    out["eval_s"] = time.perf_counter() - t0
    return out


def measure_ms_per_move(spec_json: str, num_sims: int) -> float:
    az = BlauAgent.from_triaxial_json(spec_json, num_sims=num_sims)
    moves = 0
    t0 = time.perf_counter()
    for n in (2, 4):
        g = BlauState([f"p{i}" for i in range(n)])
        while True:
            g.start_round()
            while True:
                mv = az.choose_action(g)
                moves += 1
                if g.do_move(mv):
                    break
            if g.finish_round():
                break
    return 1000.0 * (time.perf_counter() - t0) / max(1, moves)


def make_trainer(
    params, lr: float, weight_decay: float, total_steps: int, ema_decay: float = 0.996
):
    sched = optax.warmup_cosine_decay_schedule(
        init_value=lr * 0.1,
        peak_value=lr,
        warmup_steps=max(1, total_steps // 20),
        decay_steps=max(2, total_steps),
        end_value=lr * 0.15,
    )
    opt = optax.chain(
        optax.clip_by_global_norm(2.0),
        optax.adamw(learning_rate=sched, weight_decay=weight_decay),
    )
    opt_state = opt.init(params)
    ema_params = jax.tree_util.tree_map(lambda x: x.copy(), params)

    @jax.jit
    def step(p, ema, st, x_raw, legal, pi_t, win_t, mg_t, rd_t, bon_t):
        (loss, metrics), grads = jax.value_and_grad(compute_az_loss, has_aux=True)(
            p, x_raw, legal, pi_t, win_t, mg_t, rd_t, bon_t
        )
        updates, st = opt.update(grads, st, p)
        p = optax.apply_updates(p, updates)
        ema = jax.tree_util.tree_map(
            lambda e, a: ema_decay * e + (1.0 - ema_decay) * a, ema, p
        )
        return p, ema, st, loss, metrics

    return step, opt_state, ema_params


def main() -> None:
    ap = ArgumentParser()
    ap.add_argument("--verify_parity", action="store_true")
    ap.add_argument("--state_dir", type=Path, default=Path("az_runs/exp1"))
    ap.add_argument("--resume_json", type=Path, default=None)
    ap.add_argument("--bootstrap_games", type=int, default=3000)
    ap.add_argument("--bootstrap_chunks", type=int, default=4)
    ap.add_argument("--bootstrap_passes", type=int, default=2)
    ap.add_argument("--rl_iters", type=int, default=20)
    ap.add_argument("--games_per_iter", type=int, default=240)
    ap.add_argument("--selfplay_sims", type=int, default=48)
    ap.add_argument("--gumbel_max_actions", type=int, default=12)
    ap.add_argument("--eval_sims", type=int, default=64)
    ap.add_argument("--eval_games", type=int, default=60)
    ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--train_steps_per_iter", type=int, default=350)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--replay_cap", type=int, default=400_000)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.verify_parity:
        verify_rust_jax_parity()
        return

    args.state_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.state_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.state_dir / "history.jsonl"

    rng = np.random.default_rng(args.seed)
    if args.resume_json is not None:
        params = import_triaxial_json(args.resume_json.read_text())
        print(
            f"Resumed Pure-Raw TriAxialPolicyValueNet ({count_params(params):,} params) "
            f"from {args.resume_json}",
            flush=True,
        )
    else:
        params = init_triaxial_pv_net(jax.random.PRNGKey(args.seed))
        print(
            f"Initialized Pure-Raw TriAxialPolicyValueNet ({count_params(params):,} params)",
            flush=True,
        )

    # Phase 1: Fast supervised warm-start from Tiers 4-6 (imitation policy + multi-player value)
    bs_steps_est = (
        args.bootstrap_chunks
        * args.bootstrap_passes
        * max(1, int((args.bootstrap_games * 42) // args.batch_size))
    )
    rl_steps_est = args.rl_iters * args.train_steps_per_iter
    step_fn, opt_state, ema_params = make_trainer(
        params,
        lr=args.lr,
        weight_decay=5e-4,
        total_steps=bs_steps_est + rl_steps_est,
    )

    buf: dict[str, np.ndarray] | None = None

    def append_buf(new_b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        nonlocal buf
        if buf is None:
            buf = new_b
        else:
            for k in buf:
                buf[k] = np.concatenate([buf[k], new_b[k]], axis=0)
        if len(buf["n"]) > args.replay_cap:
            for k in buf:
                buf[k] = buf[k][-args.replay_cap :]
        return buf

    def train_steps(data_src: dict[str, np.ndarray], n_steps: int):
        nonlocal params, ema_params, opt_state
        n = len(data_src["n"])
        x_raw = jnp.asarray(data_src["x_raw"])
        legal = jnp.asarray(data_src["legal"])
        pi_t = jnp.asarray(data_src["pi"])
        win_t = jnp.asarray(data_src["win"])
        mg_t = jnp.asarray(data_src["margin"])
        rd_t = jnp.asarray(data_src["rdelta"])
        bon_t = jnp.asarray(data_src["bonus"])
        metrics_acc = np.zeros(4, dtype=np.float64)
        for _ in range(n_steps):
            b = rng.integers(0, n, size=min(args.batch_size, n))
            params, ema_params, opt_state, _, mets = step_fn(
                params,
                ema_params,
                opt_state,
                x_raw[b],
                legal[b],
                pi_t[b],
                win_t[b],
                mg_t[b],
                rd_t[b],
                bon_t[b],
            )
            metrics_acc += np.asarray([float(m) for m in mets])
        return metrics_acc / max(1, n_steps)

    best_excess_wr = -1e9

    def excess_wr(ev: dict) -> float:
        return (
            (ev["wr_2p"] - 0.5) + (ev["wr_3p"] - 1.0 / 3.0) + (ev["wr_4p"] - 0.25)
        ) / 3.0

    if args.bootstrap_chunks > 0 and args.bootstrap_games > 0:
        print(
            f"\n=== Phase 1: Supervised Warm-Start ({args.bootstrap_chunks} chunks x "
            f"{args.bootstrap_games} games from Tiers 4-6) ===",
            flush=True,
        )
        pool = [BlauAgent(4), BlauAgent(5), BlauAgent(6)]
        for c in range(1, args.bootstrap_chunks + 1):
            t0 = time.perf_counter()
            ms = []
            for g in range(args.bootstrap_games):
                n = (2, 2, 3, 4)[g % 4]
                picks = rng.choice(len(pool), size=n, p=[0.30, 0.45, 0.25])
                ms.append([pool[int(i)] for i in picks])
            batch = unpack_az_batch(collect_imitation_data(ms))
            t_col = time.perf_counter() - t0
            append_buf(batch)
            steps = max(1, len(batch["n"]) // args.batch_size)
            t1 = time.perf_counter()
            l_pol, l_win, mg_rmse, top1 = train_steps(batch, steps)
            t_tr = time.perf_counter() - t1
            print(
                f"  [bootstrap {c}/{args.bootstrap_chunks}] +{len(batch['n']):,} turns "
                f"(col={t_col:.1f}s tr={t_tr:.1f}s) | pol_ce={l_pol:.3f} top1={top1 * 100:.1f}% "
                f"win_ce={l_win:.3f} mg_rmse={mg_rmse:.2f}",
                flush=True,
            )

        assert buf is not None
        for p_idx in range(2, args.bootstrap_passes + 1):
            t1 = time.perf_counter()
            steps = max(1, len(buf["n"]) // args.batch_size)
            l_pol, l_win, mg_rmse, top1 = train_steps(buf, steps)
            t_tr = time.perf_counter() - t1
            print(
                f"  [bootstrap pass {p_idx}/{args.bootstrap_passes}] {len(buf['n']):,} turns "
                f"(tr={t_tr:.1f}s) | pol_ce={l_pol:.3f} top1={top1 * 100:.1f}% "
                f"win_ce={l_win:.3f} mg_rmse={mg_rmse:.2f}",
                flush=True,
            )

        spec_bs = export_triaxial_json(ema_params)
        (ckpt_dir / "bootstrap.json").write_text(spec_bs)
        ms_mv = measure_ms_per_move(spec_bs, args.eval_sims)
        ev = eval_vs_tier6(
            spec_bs, num_sims=args.eval_sims, games_per_n=args.eval_games
        )
        ex = excess_wr(ev)
        if ex > best_excess_wr:
            best_excess_wr = ex
            (ckpt_dir / "best.json").write_text(spec_bs)
        print(
            f"  [bootstrap eval vs Tier6 | {args.eval_sims} sims = {ms_mv:.1f}ms/mv] "
            f"2p={ev['wr_2p'] * 100:.1f}% ({ev['mg_2p']:+.2f}) | "
            f"3p={ev['wr_3p'] * 100:.1f}% ({ev['mg_3p']:+.2f}) | "
            f"4p={ev['wr_4p'] * 100:.1f}% ({ev['mg_4p']:+.2f})",
            flush=True,
        )
        with log_path.open("a") as f:
            f.write(json.dumps({"phase": "bootstrap", "iter": 0, **ev}) + "\n")
        save_progress_plot(log_path, args.state_dir / "az_progress.png", args.eval_sims)

    # Phase 2: Iterative Gumbel AlphaZero Self-Play RL!
    print(
        f"\n=== Phase 2: Gumbel AlphaZero Self-Play ({args.rl_iters} iters x "
        f"{args.games_per_iter} games @ {args.selfplay_sims} sims) ===",
        flush=True,
    )
    for it in range(1, args.rl_iters + 1):
        spec_cur = export_triaxial_json(ema_params)
        t0 = time.perf_counter()
        sp_batch = unpack_az_batch(
            play_alphazero_selfplay(
                spec_cur,
                num_games=args.games_per_iter,
                num_sims=args.selfplay_sims,
                gumbel_max_actions=args.gumbel_max_actions,
            )
        )
        t_sp = time.perf_counter() - t0
        cur_buf = append_buf(sp_batch)

        t1 = time.perf_counter()
        l_pol, l_win, mg_rmse, top1 = train_steps(cur_buf, args.train_steps_per_iter)
        t_tr = time.perf_counter() - t1

        msg = (
            f"  [az iter {it:02d}/{args.rl_iters}] +{len(sp_batch['n']):,} turns "
            f"buf={len(cur_buf['n']):,} (sp={t_sp:.1f}s tr={t_tr:.1f}s) | "
            f"pol_ce={l_pol:.3f} top1={top1 * 100:.1f}% win_ce={l_win:.3f} mg_rmse={mg_rmse:.2f}"
        )
        rec = {
            "phase": "rl",
            "iter": it,
            "pol_ce": round(float(l_pol), 4),
            "top1": round(float(top1), 4),
            "win_ce": round(float(l_win), 4),
            "mg_rmse": round(float(mg_rmse), 4),
        }
        if it % args.eval_every == 0 or it == args.rl_iters:
            spec_new = export_triaxial_json(ema_params)
            (ckpt_dir / f"iter_{it:03d}.json").write_text(spec_new)
            (ckpt_dir / "latest.json").write_text(spec_new)
            ev = eval_vs_tier6(
                spec_new, num_sims=args.eval_sims, games_per_n=args.eval_games
            )
            ex = excess_wr(ev)
            is_best = ex > best_excess_wr
            if is_best:
                best_excess_wr = ex
                (ckpt_dir / "best.json").write_text(spec_new)
            rec.update(ev)
            star = " *BEST*" if is_best else ""
            msg += (
                f" || vs T6: 2p={ev['wr_2p'] * 100:.1f}%({ev['mg_2p']:+.1f}) "
                f"3p={ev['wr_3p'] * 100:.1f}%({ev['mg_3p']:+.1f}) "
                f"4p={ev['wr_4p'] * 100:.1f}%({ev['mg_4p']:+.1f}){star}"
            )
        print(msg, flush=True)
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if it % args.eval_every == 0 or it == args.rl_iters:
            save_progress_plot(
                log_path, args.state_dir / "az_progress.png", args.eval_sims
            )

    save_progress_plot(log_path, args.state_dir / "az_progress.png", args.eval_sims)


if __name__ == "__main__":
    main()
