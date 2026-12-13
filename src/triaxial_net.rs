//! Pure-Rust `f32` inference for the raw-state Tri-Axial Policy + Multi-Player
//! Value network used by AlphaZero / Gumbel MCTS.
//!
//! Takes only the lossless 303-float raw state (`extract_raw_state` from the
//! acting player's perspective, zero hand-crafted features) and outputs in a
//! single forward pass:
//! - `policy_logits`: 300 logits aligned with `GameState::canonical_legal_actions`
//!   (`slot * 30 + color * 6 + working_row`, `slot 0 = center`, `1..=9 = sorted factories`)
//! - `win_probs`: probability distribution over active players `0..n` (rotated so
//!   index `0` is `curr_player_idx`)
//! - `margins`: predicted terminal score margin for each active player `0..n`

use crate::game_state::{ACTION_SPACE, GameState};
use crate::value_model::{RAW_PLAYER_DIM, RAW_STATE_DIM, extract_raw_state};
use serde::{Deserialize, Serialize};

/// Cell `(r, c)` color index: `(c + 5 - r) % 5`.
const CELL_COLOR: [[usize; 5]; 5] = [
    [0, 1, 2, 3, 4],
    [4, 0, 1, 2, 3],
    [3, 4, 0, 1, 2],
    [2, 3, 4, 0, 1],
    [1, 2, 3, 4, 0],
];

/// For each color `k` and row `r`, landing column is `(k + r) % 5`.
const COLOR_COL: [[usize; 5]; 5] = [
    [0, 1, 2, 3, 4],
    [1, 2, 3, 4, 0],
    [2, 3, 4, 0, 1],
    [3, 4, 0, 1, 2],
    [4, 0, 1, 2, 3],
];

#[inline]
fn gelu(x: f32) -> f32 {
    // Exact match for JAX `jax.nn.gelu(x, approximate=True)`
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearF32 {
    pub in_dim: usize,
    /// Row-major `(out_dim, in_dim)` weight matrix.
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl LinearF32 {
    #[inline]
    pub fn out_dim(&self) -> usize {
        self.b.len()
    }

    #[inline]
    fn forward(&self, input: &[f32], out: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim());
        debug_assert_eq!(self.w.len(), self.out_dim() * self.in_dim);
        for ((row, &bias), dst) in self
            .w
            .chunks_exact(self.in_dim)
            .zip(&self.b)
            .zip(out.iter_mut())
        {
            let mut sum = bias;
            for (&wij, &xj) in row.iter().zip(input) {
                sum += wij * xj;
            }
            *dst = sum;
        }
    }

    #[inline]
    fn forward_gelu(&self, input: &[f32], out: &mut [f32]) {
        self.forward(input, out);
        for v in out.iter_mut() {
            *v = gelu(*v);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerNormF32 {
    pub g: Vec<f32>,
    pub b: Vec<f32>,
}

impl LayerNormF32 {
    #[inline]
    fn forward(&self, input: &[f32], out: &mut [f32]) {
        let d = self.g.len();
        debug_assert_eq!(input.len(), d);
        debug_assert_eq!(out.len(), d);
        let mean: f32 = input.iter().sum::<f32>() / d as f32;
        let var: f32 =
            input.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>()
                / d as f32;
        let inv_std = 1.0 / (var + 1e-5).sqrt();
        for i in 0..d {
            out[i] = self.g[i] * (input[i] - mean) * inv_std + self.b[i];
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriAxialBlock {
    pub ln1: LayerNormF32,
    /// Row mixing `(5, 5)` row-major: `r_msg[i, k] = sum_j x[i, j] * row_mix[j, k]`
    pub row_mix: Vec<f32>,
    /// Col mixing `(5, 5)` row-major: `c_msg[k, j] = sum_i x[i, j] * col_mix[i, k]`
    pub col_mix: Vec<f32>,
    /// Color-diagonal mixing `(5, 5)` row-major: `d_msg[color, q] = sum_r clr[color, r] * clr_mix[r, q]`
    pub clr_mix: Vec<f32>,
    pub mix_proj: LinearF32,
    pub ln2: LayerNormF32,
    pub ff1: LinearF32,
    pub ff2: LinearF32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttnBlock {
    pub ln1: LayerNormF32,
    pub qkv: LinearF32,
    pub proj: LinearF32,
    pub ln2: LayerNormF32,
    pub ff1: LinearF32,
    pub ff2: LinearF32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriAxialNet {
    pub d_cell: usize,
    pub d_model: usize,
    pub d_fac: usize,
    pub d_pol: usize,
    pub num_heads: usize,

    // Board Tri-Axial encoder (shared across all 4 players)
    pub cell_in: LinearF32,
    /// Flattened `(5, 5, d_cell)` positional embeddings.
    pub cell_pos: Vec<f32>,
    pub board_blocks: Vec<TriAxialBlock>,
    pub board_ln: LayerNormF32,
    pub board_flat_proj: LinearF32,
    pub player_fuse: LinearF32,
    pub player_val_head: LinearF32,

    // Table DeepSets encoder
    pub fac1: LinearF32,
    pub fac2: LinearF32,
    pub center_enc: LinearF32,
    pub table_proj: LinearF32,

    // Cross-player attention
    /// Flattened `(4, d_model)` slot embeddings.
    pub slot_emb: Vec<f32>,
    pub fuse_tok: LinearF32,
    pub attn_blocks: Vec<AttnBlock>,

    // Shared multi-player value head (applied to every active player slot)
    pub head_ln: LayerNormF32,
    pub head1: LinearF32,
    pub head2: LinearF32,

    // Permutation-equivariant bilinear policy head (300 logits)
    pub pol_src_proj: LinearF32,
    /// Flattened `(5, d_pol)` color embeddings.
    pub pol_color_emb: Vec<f32>,
    /// Flattened `(6, d_pol)` exact tile-count bucket embeddings (`0, 1, 2, 3, 4, 5+`).
    pub pol_cnt_emb: Vec<f32>,
    /// Context-conditioned weights (`d_model -> 4`) for `[exact_fit, underfill, overflow, start_grab]`.
    pub pol_fit_proj: LinearF32,
    pub pol_cell_proj: LinearF32,
    pub pol_trash_proj: LinearF32,
    /// Length `6` bias per working row (`0..5` + trash `5`).
    pub pol_row_bias: Vec<f32>,
}

/// Reusable scratch buffers for zero-allocation [`TriAxialNet`] inference
/// across MCTS simulations.
#[derive(Debug, Clone)]
pub struct TriAxialScratch {
    p_tok: Vec<f32>,
    h_me: Vec<f32>,
    h: Vec<f32>,
    x_ln: Vec<f32>,
    r_msg: Vec<f32>,
    c_msg: Vec<f32>,
    d_msg: Vec<f32>,
    cat4: Vec<f32>,
    delta: Vec<f32>,
    ff_mid: Vec<f32>,
    b_proj: Vec<f32>,
    fuse_in: Vec<f32>,
    src_h: Vec<f32>,
    fac_mid: Vec<f32>,
    f_sum: Vec<f32>,
    f_max: Vec<f32>,
    table_in: Vec<f32>,
    table_emb: Vec<f32>,
    tok: Vec<f32>,
    fuse_tok_in: Vec<f32>,
    ln_buf: Vec<f32>,
    qkv_buf: Vec<f32>,
    attn_out: Vec<f32>,
    proj_buf: Vec<f32>,
    attn_ff: Vec<f32>,
    head_in: Vec<f32>,
    head_ln_out: Vec<f32>,
    head_h: Vec<f32>,
    head_out: Vec<f32>,
    opp_max: Vec<f32>,
    opp_mean: Vec<f32>,
    src_base: Vec<f32>,
    dst_q: Vec<f32>,
    cell_q_in: Vec<f32>,
    trash_q_in: Vec<f32>,
    k_vec: Vec<f32>,
}

/// Output of a single forward pass of [`TriAxialNet`].
///
/// Player arrays (`win_probs`, `margins`) are indexed in **rotated perspective**:
/// slot `0` is `game.curr_player_idx`, slot `k` is `(curr_player_idx + k) % n`.
#[derive(Debug, Clone)]
pub struct PolicyValueOutput {
    pub policy_logits: [f32; ACTION_SPACE],
    /// Probability distribution over active players `0..n` (sums to 1.0).
    pub win_probs: [f32; 4],
    /// Predicted terminal score margin for each active player `0..n`.
    pub margins: [f32; 4],
}

impl PolicyValueOutput {
    /// Combined bounded MCTS value for rotated player slot `slot` in `0..n`.
    #[inline]
    pub fn mcts_value(&self, slot: usize) -> f32 {
        self.win_probs[slot] + 0.05 * (self.margins[slot] / 20.0).tanh()
    }
}

impl TriAxialNet {
    pub fn from_json(json: &str) -> Result<Self, String> {
        let net: Self =
            serde_json::from_str(json).map_err(|e| e.to_string())?;
        net.validate()?;
        Ok(net)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.d_cell == 0
            || self.d_model == 0
            || self.d_fac == 0
            || self.d_pol == 0
        {
            return Err("Dimensions must be non-zero.".into());
        }
        if !self.d_model.is_multiple_of(self.num_heads) {
            return Err("d_model must be divisible by num_heads.".into());
        }
        if self.cell_pos.len() != 25 * self.d_cell {
            return Err("cell_pos length mismatch.".into());
        }
        if self.slot_emb.len() != 4 * self.d_model {
            return Err("slot_emb length mismatch.".into());
        }
        if self.pol_color_emb.len() != 5 * self.d_pol {
            return Err("pol_color_emb length mismatch.".into());
        }
        if self.pol_cnt_emb.len() != 6 * self.d_pol {
            return Err("pol_cnt_emb length mismatch.".into());
        }
        if self.pol_fit_proj.in_dim != self.d_model
            || self.pol_fit_proj.out_dim() != 4
        {
            return Err("pol_fit_proj shape mismatch.".into());
        }
        if self.pol_row_bias.len() != 6 {
            return Err("pol_row_bias must have length 6.".into());
        }
        Ok(())
    }

    /// Allocates reusable scratch buffers sized for this network.
    pub fn new_scratch(&self) -> TriAxialScratch {
        let d_cell = self.d_cell;
        let d_model = self.d_model;
        let d_fac = self.d_fac;
        let d_pol = self.d_pol;
        let b_proj_dim = self.board_flat_proj.out_dim();
        let head_in_dim = 6 * d_model + 11;
        TriAxialScratch {
            p_tok: vec![0.0; 4 * d_model],
            h_me: vec![0.0; 25 * d_cell],
            h: vec![0.0; 25 * d_cell],
            x_ln: vec![0.0; 25 * d_cell],
            r_msg: vec![0.0; 25 * d_cell],
            c_msg: vec![0.0; 25 * d_cell],
            d_msg: vec![0.0; 25 * d_cell],
            cat4: vec![0.0; 4 * d_cell],
            delta: vec![0.0; d_cell],
            ff_mid: vec![0.0; 2 * d_cell],
            b_proj: vec![0.0; b_proj_dim],
            fuse_in: vec![0.0; b_proj_dim + 2 * d_cell + 13],
            src_h: vec![0.0; 10 * d_fac],
            fac_mid: vec![0.0; self.fac1.out_dim()],
            f_sum: vec![0.0; d_fac],
            f_max: vec![0.0; d_fac],
            table_in: vec![0.0; 2 * d_fac + 18],
            table_emb: vec![0.0; d_model],
            tok: vec![0.0; 4 * d_model],
            fuse_tok_in: vec![0.0; 2 * d_model + 2],
            ln_buf: vec![0.0; 4 * d_model],
            qkv_buf: vec![0.0; 4 * 3 * d_model],
            attn_out: vec![0.0; d_model],
            proj_buf: vec![0.0; d_model],
            attn_ff: vec![0.0; 2 * d_model],
            head_in: vec![0.0; head_in_dim],
            head_ln_out: vec![0.0; head_in_dim],
            head_h: vec![0.0; d_model],
            head_out: vec![0.0; self.head2.out_dim()],
            opp_max: vec![0.0; d_model],
            opp_mean: vec![0.0; d_model],
            src_base: vec![0.0; 10 * d_pol],
            dst_q: vec![0.0; 5 * 6 * d_pol],
            cell_q_in: vec![0.0; d_cell + d_model],
            trash_q_in: vec![0.0; d_model + 5],
            k_vec: vec![0.0; d_pol],
        }
    }

    /// Evaluates a `GameState` from `game.curr_player_idx`'s perspective.
    pub fn evaluate_game(&self, game: &GameState) -> PolicyValueOutput {
        let mut scratch = self.new_scratch();
        self.evaluate_game_with_scratch(game, &mut scratch)
    }

    /// Evaluates a `GameState` reusing `scratch` (zero heap allocations).
    pub fn evaluate_game_with_scratch(
        &self,
        game: &GameState,
        scratch: &mut TriAxialScratch,
    ) -> PolicyValueOutput {
        let raw = extract_raw_state(game, game.curr_player_idx);
        self.evaluate_raw_with_scratch(&raw, scratch)
    }

    /// Evaluates a raw 303-float state vector (with active player in slot 0).
    pub fn evaluate_raw(
        &self,
        x_raw: &[f32; RAW_STATE_DIM],
    ) -> PolicyValueOutput {
        let mut scratch = self.new_scratch();
        self.evaluate_raw_with_scratch(x_raw, &mut scratch)
    }

    /// Evaluates a raw 303-float state vector reusing `scratch` (zero heap allocations).
    pub fn evaluate_raw_with_scratch(
        &self,
        x_raw: &[f32; RAW_STATE_DIM],
        s: &mut TriAxialScratch,
    ) -> PolicyValueOutput {
        let d_cell = self.d_cell;
        let d_model = self.d_model;
        let d_fac = self.d_fac;
        let d_pol = self.d_pol;

        // Count active players (slots 0..n have present == 1.0).
        let mut n = 0usize;
        while n < 4 && x_raw[n * RAW_PLAYER_DIM] > 0.5 {
            n += 1;
        }
        debug_assert!(n >= 1);

        let fac_start = 4 * RAW_PLAYER_DIM;
        let center_start = fac_start + 45;
        let bag_start = center_start + 6;
        let lid_start = bag_start + 5;

        // Precompute table_by_color (/10.0), center (/10.0), bag (/20.0), lid (/20.0).
        let mut table_by_color = [0.0f32; 5];
        for c in 0..5 {
            let mut fac_sum_c = 0.0f32;
            for f in 0..9 {
                fac_sum_c += x_raw[fac_start + f * 5 + c];
            }
            table_by_color[c] =
                (fac_sum_c * 4.0 + x_raw[center_start + c] * 10.0) / 10.0;
        }

        // 1. Per-player Tri-Axial Board Encoder (shared weights across 0..n).
        let mut p_vals = [[0.0f32; 2]; 4];
        let mut p_strength = [0.0f32; 4];
        let mut raw_score = [0.0f32; 4];

        for p in 0..n {
            let p_base = p * RAW_PLAYER_DIM;
            // Build 25 * 9 cell input and run cell_in + cell_pos.
            for r in 0..5 {
                let w_row_base = p_base + 26 + r * 6;
                let w_fill = x_raw[w_row_base + 5];
                let row_empty = if w_fill < 1e-5 { 1.0f32 } else { 0.0f32 };
                let row_rem = (1.0 - w_fill) * (r + 1) as f32 / 5.0;
                for c in 0..5 {
                    let clr = CELL_COLOR[r][c];
                    let wall = x_raw[p_base + 1 + r * 5 + c];
                    let w_match = x_raw[w_row_base + clr];
                    let w_fill_cell = w_match * w_fill;
                    let w_full_cell =
                        if w_fill_cell > 0.99 { 1.0f32 } else { 0.0f32 };
                    let cell_in_vec = [
                        wall,
                        w_fill_cell,
                        w_full_cell,
                        row_empty,
                        row_rem,
                        table_by_color[clr],
                        x_raw[center_start + clr],
                        x_raw[bag_start + clr],
                        x_raw[lid_start + clr],
                    ];
                    let cell_off = (r * 5 + c) * d_cell;
                    self.cell_in.forward(
                        &cell_in_vec,
                        &mut s.h[cell_off..cell_off + d_cell],
                    );
                    for k in 0..d_cell {
                        s.h[cell_off + k] += self.cell_pos[cell_off + k];
                    }
                }
            }

            // Tri-Axial residual blocks.
            for blk in &self.board_blocks {
                for cell in 0..25 {
                    let off = cell * d_cell;
                    blk.ln1.forward(
                        &s.h[off..off + d_cell],
                        &mut s.x_ln[off..off + d_cell],
                    );
                }
                // Row mixing: r_msg[i, k] = sum_j x_ln[i, j] * row_mix[j, k]
                s.r_msg.fill(0.0);
                for i in 0..5 {
                    for j in 0..5 {
                        let x_off = (i * 5 + j) * d_cell;
                        for k in 0..5 {
                            let w = blk.row_mix[j * 5 + k];
                            let dst_off = (i * 5 + k) * d_cell;
                            for d in 0..d_cell {
                                s.r_msg[dst_off + d] += s.x_ln[x_off + d] * w;
                            }
                        }
                    }
                }
                // Col mixing: c_msg[k, j] = sum_i x_ln[i, j] * col_mix[i, k]
                s.c_msg.fill(0.0);
                for i in 0..5 {
                    for k in 0..5 {
                        let w = blk.col_mix[i * 5 + k];
                        for j in 0..5 {
                            let x_off = (i * 5 + j) * d_cell;
                            let dst_off = (k * 5 + j) * d_cell;
                            for d in 0..d_cell {
                                s.c_msg[dst_off + d] += s.x_ln[x_off + d] * w;
                            }
                        }
                    }
                }
                // Color-diagonal mixing
                s.d_msg.fill(0.0);
                for cols in &COLOR_COL {
                    for (r, &src_c) in cols.iter().enumerate() {
                        let x_off = (r * 5 + src_c) * d_cell;
                        for (q, &dst_c) in cols.iter().enumerate() {
                            let w = blk.clr_mix[r * 5 + q];
                            let dst_off = (q * 5 + dst_c) * d_cell;
                            for d in 0..d_cell {
                                s.d_msg[dst_off + d] += s.x_ln[x_off + d] * w;
                            }
                        }
                    }
                }

                // Fuse [x_ln, r_msg, c_msg, d_msg] -> residual + FFN
                for cell in 0..25 {
                    let off = cell * d_cell;
                    s.cat4[0..d_cell]
                        .copy_from_slice(&s.x_ln[off..off + d_cell]);
                    s.cat4[d_cell..2 * d_cell]
                        .copy_from_slice(&s.r_msg[off..off + d_cell]);
                    s.cat4[2 * d_cell..3 * d_cell]
                        .copy_from_slice(&s.c_msg[off..off + d_cell]);
                    s.cat4[3 * d_cell..4 * d_cell]
                        .copy_from_slice(&s.d_msg[off..off + d_cell]);
                    blk.mix_proj.forward(&s.cat4, &mut s.delta);
                    for d in 0..d_cell {
                        s.h[off + d] += s.delta[d];
                    }
                    blk.ln2.forward(
                        &s.h[off..off + d_cell],
                        &mut s.x_ln[off..off + d_cell],
                    );
                    blk.ff1.forward_gelu(
                        &s.x_ln[off..off + d_cell],
                        &mut s.ff_mid,
                    );
                    blk.ff2.forward(&s.ff_mid, &mut s.delta);
                    for d in 0..d_cell {
                        s.h[off + d] += s.delta[d];
                    }
                }
            }

            // Final board LayerNorm (store into x_ln as normalized board h).
            for cell in 0..25 {
                let off = cell * d_cell;
                self.board_ln.forward(
                    &s.h[off..off + d_cell],
                    &mut s.x_ln[off..off + d_cell],
                );
            }
            if p == 0 {
                s.h_me.copy_from_slice(&s.x_ln);
            }

            self.board_flat_proj.forward_gelu(&s.x_ln, &mut s.b_proj);
            let b_proj_dim = s.b_proj.len();
            s.fuse_in[..b_proj_dim].copy_from_slice(&s.b_proj);
            let sum_slice = &mut s.fuse_in[b_proj_dim..b_proj_dim + d_cell];
            sum_slice.fill(0.0);
            for cell in 0..25 {
                let off = cell * d_cell;
                for d in 0..d_cell {
                    sum_slice[d] += s.x_ln[off + d];
                }
            }
            for v in sum_slice.iter_mut() {
                *v /= 5.0;
            }
            let max_slice =
                &mut s.fuse_in[b_proj_dim + d_cell..b_proj_dim + 2 * d_cell];
            max_slice.copy_from_slice(&s.x_ln[0..d_cell]);
            for cell in 1..25 {
                let off = cell * d_cell;
                for d in 0..d_cell {
                    if s.x_ln[off + d] > max_slice[d] {
                        max_slice[d] = s.x_ln[off + d];
                    }
                }
            }

            let sc_off = b_proj_dim + 2 * d_cell;
            let floor_raw = x_raw[p_base + 56];
            let floor_idx = (floor_raw * 7.0).round().clamp(0.0, 7.0) as usize;
            raw_score[p] = x_raw[p_base + 57];
            s.fuse_in[sc_off] = x_raw[p_base]; // present
            s.fuse_in[sc_off + 1] = floor_raw;
            s.fuse_in[sc_off + 2] = raw_score[p];
            s.fuse_in[sc_off + 3] = x_raw[p_base + 58]; // is_start
            s.fuse_in[sc_off + 4] = x_raw[p_base + 59]; // is_curr
            for k in 0..8 {
                s.fuse_in[sc_off + 5 + k] =
                    if k == floor_idx { 1.0 } else { 0.0 };
            }

            let tok_dst = &mut s.p_tok[p * d_model..(p + 1) * d_model];
            self.player_fuse.forward_gelu(&s.fuse_in, tok_dst);
            self.player_val_head.forward(tok_dst, &mut p_vals[p]);
            p_strength[p] = raw_score[p] * 100.0 + p_vals[p][0];
        }

        // 2. Factory DeepSets + Center Encoder + Table Embedding.
        s.src_h.fill(0.0); // slot 0 = center, slots 1..10 = factories 0..9
        self.center_enc.forward_gelu(
            &x_raw[center_start..center_start + 6],
            &mut s.src_h[0..d_fac],
        );

        s.f_sum.fill(0.0);
        s.f_max.fill(0.0);
        for f in 0..9 {
            let f_slice = &x_raw[fac_start + f * 5..fac_start + (f + 1) * 5];
            let active = f_slice.iter().sum::<f32>() > 1e-6;
            if active {
                self.fac1.forward_gelu(f_slice, &mut s.fac_mid);
                let dst = &mut s.src_h[(f + 1) * d_fac..(f + 2) * d_fac];
                self.fac2.forward_gelu(&s.fac_mid, dst);
                for d in 0..d_fac {
                    s.f_sum[d] += dst[d];
                    if dst[d] > s.f_max[d] {
                        s.f_max[d] = dst[d];
                    }
                }
            }
        }
        for v in &mut s.f_sum {
            *v /= 4.0;
        }
        s.table_in[0..d_fac].copy_from_slice(&s.f_sum);
        s.table_in[d_fac..2 * d_fac].copy_from_slice(&s.f_max);
        s.table_in[2 * d_fac..].copy_from_slice(&x_raw[center_start..]);
        self.table_proj.forward_gelu(&s.table_in, &mut s.table_emb);

        // 3. Cross-Player Self-Attention over active players 0..n.
        for p in 0..n {
            s.fuse_tok_in[0..d_model]
                .copy_from_slice(&s.p_tok[p * d_model..(p + 1) * d_model]);
            s.fuse_tok_in[d_model..2 * d_model].copy_from_slice(&s.table_emb);
            s.fuse_tok_in[2 * d_model] = p_vals[p][0];
            s.fuse_tok_in[2 * d_model + 1] = p_vals[p][1];
            let dst = &mut s.tok[p * d_model..(p + 1) * d_model];
            self.fuse_tok.forward_gelu(&s.fuse_tok_in, dst);
            for d in 0..d_model {
                dst[d] += self.slot_emb[p * d_model + d];
            }
        }

        let num_heads = self.num_heads;
        let dh = d_model / num_heads;
        let inv_sqrt_dh = 1.0 / (dh as f32).sqrt();

        for blk in &self.attn_blocks {
            for p in 0..n {
                let off = p * d_model;
                blk.ln1.forward(
                    &s.tok[off..off + d_model],
                    &mut s.ln_buf[off..off + d_model],
                );
                blk.qkv.forward(
                    &s.ln_buf[off..off + d_model],
                    &mut s.qkv_buf[p * 3 * d_model..(p + 1) * 3 * d_model],
                );
            }
            for p in 0..n {
                s.attn_out.fill(0.0);
                let q_base = p * 3 * d_model;
                for h_idx in 0..num_heads {
                    let mut logits = [0.0f32; 4];
                    let mut max_l = f32::NEG_INFINITY;
                    for (slot_i, slot) in logits.iter_mut().enumerate().take(n)
                    {
                        let k_base =
                            slot_i * 3 * d_model + d_model + h_idx * dh;
                        let mut dot = 0.0f32;
                        for d in 0..dh {
                            dot += s.qkv_buf[q_base + h_idx * dh + d]
                                * s.qkv_buf[k_base + d];
                        }
                        let l = dot * inv_sqrt_dh;
                        *slot = l;
                        if l > max_l {
                            max_l = l;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for slot in logits.iter_mut().take(n) {
                        *slot = (*slot - max_l).exp();
                        sum_exp += *slot;
                    }
                    for (slot_i, &val) in logits.iter().enumerate().take(n) {
                        let w = val / sum_exp;
                        let v_base =
                            slot_i * 3 * d_model + 2 * d_model + h_idx * dh;
                        for d in 0..dh {
                            s.attn_out[h_idx * dh + d] +=
                                w * s.qkv_buf[v_base + d];
                        }
                    }
                }
                blk.proj.forward(&s.attn_out, &mut s.proj_buf);
                let off = p * d_model;
                for d in 0..d_model {
                    s.tok[off + d] += s.proj_buf[d];
                }
                blk.ln2.forward(
                    &s.tok[off..off + d_model],
                    &mut s.ln_buf[off..off + d_model],
                );
                blk.ff1.forward_gelu(
                    &s.ln_buf[off..off + d_model],
                    &mut s.attn_ff,
                );
                blk.ff2.forward(&s.attn_ff, &mut s.proj_buf);
                for d in 0..d_model {
                    s.tok[off + d] += s.proj_buf[d];
                }
            }
        }

        // 4. Shared Multi-Player Competitive Value Head (for all active players 0..n).
        let mut margins = [0.0f32; 4];
        let mut win_logits = [f32::NEG_INFINITY; 4];

        for p in 0..n {
            let me_off = p * d_model;
            let me_tok = &s.tok[me_off..me_off + d_model];
            s.opp_max.fill(f32::NEG_INFINITY);
            s.opp_mean.fill(0.0);
            let mut max_opp_s = f32::NEG_INFINITY;
            let mut sum_opp_s = 0.0f32;
            let mut max_opp_rs = f32::NEG_INFINITY;
            let mut sum_opp_rs = 0.0f32;
            let mut opp_cnt = 0.0f32;

            for j in 0..n {
                if j == p {
                    continue;
                }
                opp_cnt += 1.0;
                let j_off = j * d_model;
                for d in 0..d_model {
                    let v = s.tok[j_off + d];
                    if v > s.opp_max[d] {
                        s.opp_max[d] = v;
                    }
                    s.opp_mean[d] += v;
                }
                if p_strength[j] > max_opp_s {
                    max_opp_s = p_strength[j];
                }
                sum_opp_s += p_strength[j];
                if raw_score[j] > max_opp_rs {
                    max_opp_rs = raw_score[j];
                }
                sum_opp_rs += raw_score[j];
            }
            if opp_cnt > 0.0 {
                for v in &mut s.opp_mean {
                    *v /= opp_cnt;
                }
            } else {
                s.opp_max.fill(0.0);
                max_opp_s = p_strength[p];
                sum_opp_s = p_strength[p];
                max_opp_rs = raw_score[p];
                sum_opp_rs = raw_score[p];
                opp_cnt = 1.0;
            }
            let mean_opp_s = (sum_opp_s / opp_cnt) / 50.0;
            let max_opp_s_n = max_opp_s / 50.0;
            let me_s_n = p_strength[p] / 50.0;
            let mean_opp_rs = sum_opp_rs / opp_cnt;
            let me_rs = raw_score[p];

            s.head_in[0..d_model].copy_from_slice(me_tok);
            s.head_in[d_model..2 * d_model].copy_from_slice(&s.opp_max);
            for d in 0..d_model {
                s.head_in[2 * d_model + d] = me_tok[d] - s.opp_max[d];
                s.head_in[3 * d_model + d] = s.opp_mean[d];
                s.head_in[4 * d_model + d] = me_tok[d] - s.opp_mean[d];
            }
            s.head_in[5 * d_model..6 * d_model].copy_from_slice(&s.table_emb);
            let sc = 6 * d_model;
            s.head_in[sc] = me_s_n;
            s.head_in[sc + 1] = max_opp_s_n;
            s.head_in[sc + 2] = me_s_n - max_opp_s_n;
            s.head_in[sc + 3] = mean_opp_s;
            s.head_in[sc + 4] = me_s_n - mean_opp_s;
            s.head_in[sc + 5] = max_opp_s_n - mean_opp_s;
            s.head_in[sc + 6] = me_rs;
            s.head_in[sc + 7] = max_opp_rs;
            s.head_in[sc + 8] = me_rs - max_opp_rs;
            s.head_in[sc + 9] = mean_opp_rs;
            s.head_in[sc + 10] = me_rs - mean_opp_rs;

            self.head_ln.forward(&s.head_in, &mut s.head_ln_out);
            self.head1.forward_gelu(&s.head_ln_out, &mut s.head_h);
            self.head2.forward(&s.head_h, &mut s.head_out);
            margins[p] = s.head_out[0] + (p_strength[p] - max_opp_s);
            win_logits[p] = s.head_out[1];
        }

        // Softmax win_logits over active players 0..n -> win_probs.
        let mut win_probs = [0.0f32; 4];
        let max_wl = win_logits[..n]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum_wl = 0.0f32;
        for p in 0..n {
            win_probs[p] = (win_logits[p] - max_wl).exp();
            sum_wl += win_probs[p];
        }
        for slot in win_probs.iter_mut().take(n) {
            *slot /= sum_wl;
        }

        // 5. Permutation-Equivariant Bilinear Policy Head (300 logits for slot 0).
        for src in 0..10 {
            self.pol_src_proj.forward(
                &s.src_h[src * d_fac..(src + 1) * d_fac],
                &mut s.src_base[src * d_pol..(src + 1) * d_pol],
            );
        }

        // Destination queries Q[color 0..5][row 0..6][d_pol] + context-conditioned fit weights.
        let me_tok = &s.tok[0..d_model];
        let mut fit_w = [0.0f32; 4];
        self.pol_fit_proj.forward(me_tok, &mut fit_w);

        let mut me_row_rem = [0.0f32; 5];
        for (r, rem_slot) in me_row_rem.iter_mut().enumerate() {
            let w_fill = x_raw[26 + r * 6 + 5];
            *rem_slot = ((1.0 - w_fill) * (r + 1) as f32).round();
        }
        let center_has_start = x_raw[center_start + 5];

        for (c, cols) in COLOR_COL.iter().enumerate() {
            for (r, &col) in cols.iter().enumerate() {
                let cell_off = (r * 5 + col) * d_cell;
                s.cell_q_in[0..d_cell]
                    .copy_from_slice(&s.h_me[cell_off..cell_off + d_cell]);
                s.cell_q_in[d_cell..].copy_from_slice(me_tok);
                let q_off = (c * 6 + r) * d_pol;
                self.pol_cell_proj.forward_gelu(
                    &s.cell_q_in,
                    &mut s.dst_q[q_off..q_off + d_pol],
                );
            }
            s.trash_q_in[0..d_model].copy_from_slice(me_tok);
            for k in 0..5 {
                s.trash_q_in[d_model + k] = if k == c { 1.0 } else { 0.0 };
            }
            let q_off = (c * 6 + 5) * d_pol;
            self.pol_trash_proj.forward_gelu(
                &s.trash_q_in,
                &mut s.dst_q[q_off..q_off + d_pol],
            );
        }

        let inv_sqrt_dpol = 1.0 / (d_pol as f32).sqrt();
        let mut policy_logits = [0.0f32; ACTION_SPACE];
        for src in 0..10 {
            let sb_off = src * d_pol;
            let start_grab = if src == 0 { center_has_start } else { 0.0 };
            for c in 0..5 {
                let raw_cnt = if src == 0 {
                    (x_raw[center_start + c] * 10.0).round()
                } else {
                    (x_raw[fac_start + (src - 1) * 5 + c] * 4.0).round()
                };
                let cnt_bucket = (raw_cnt as usize).min(5);
                let ce_off = c * d_pol;
                let cb_off = cnt_bucket * d_pol;
                for d in 0..d_pol {
                    s.k_vec[d] = gelu(
                        s.src_base[sb_off + d]
                            + self.pol_color_emb[ce_off + d]
                            + self.pol_cnt_emb[cb_off + d],
                    );
                }
                for (r, &rem) in me_row_rem.iter().enumerate() {
                    let q_off = (c * 6 + r) * d_pol;
                    let mut dot = 0.0f32;
                    for d in 0..d_pol {
                        dot += s.k_vec[d] * s.dst_q[q_off + d];
                    }
                    let diff = raw_cnt - rem;
                    let exact_fit = if diff.abs() < 0.5 && raw_cnt > 0.5 {
                        1.0
                    } else {
                        0.0
                    };
                    let underfill = (-diff).max(0.0) / 5.0;
                    let overflow = diff.max(0.0) / 5.0;
                    let fit_bonus = fit_w[0] * exact_fit
                        + fit_w[1] * underfill
                        + fit_w[2] * overflow
                        + fit_w[3] * start_grab;
                    policy_logits[src * 30 + c * 6 + r] =
                        dot * inv_sqrt_dpol + self.pol_row_bias[r] + fit_bonus;
                }
                // Trash destination (r == 5)
                let q_off = (c * 6 + 5) * d_pol;
                let mut dot = 0.0f32;
                for d in 0..d_pol {
                    dot += s.k_vec[d] * s.dst_q[q_off + d];
                }
                let fit_bonus =
                    fit_w[2] * (raw_cnt / 5.0) + fit_w[3] * start_grab;
                policy_logits[src * 30 + c * 6 + 5] =
                    dot * inv_sqrt_dpol + self.pol_row_bias[5] + fit_bonus;
            }
        }

        PolicyValueOutput {
            policy_logits,
            win_probs,
            margins,
        }
    }
}
