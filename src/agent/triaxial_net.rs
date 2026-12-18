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
use crate::player_move::Move;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

/// Per-player lossless raw state encoding dimension:
/// - `present` (1) + `wall` (25) + `working_rows` (5 * (5 color one-hot + fill) = 30)
/// - `floor_len / 7.0` (1) + `score / 100.0` (1) + `is_start` (1) + `is_curr` (1)
pub const RAW_PLAYER_DIM: usize = 60;

/// Total lossless raw state encoding dimension (303 floats):
/// - 4 player slots rotated so slot 0 is `my_idx` (`4 * 60 = 240`)
/// - 9 sorted factories × 5 colors (`/ 4.0`, `45`)
/// - center: 5 color counts (`/ 10.0`) + start token flag (`6`)
/// - public tile memory: bag (`/ 20.0`, `5`) + box lid (`/ 20.0`, `5`)
/// - global metadata: `round_number / 6.0`, `num_players / 4.0` (`2`)
pub const RAW_STATE_DIM: usize = 4 * RAW_PLAYER_DIM + 9 * 5 + 6 + 10 + 2;

/// Lossless, zero-feature-engineering state encoding from `my_idx`'s perspective.
pub fn extract_raw_state(
    game: &GameState,
    my_idx: usize,
) -> [f32; RAW_STATE_DIM] {
    let mut out = [0.0f32; RAW_STATE_DIM];
    let n = game.players.len();
    let ct = game.canonical_table_and_bags();
    let has_table_tiles = ct.factories[0] != [0; 5] || ct.center != [0; 5];
    let start_taken = !game.is_start_token_available();

    for slot in 0..n.min(4) {
        let p_idx = (my_idx + slot) % n;
        let p = &game.players[p_idx];
        let base = slot * RAW_PLAYER_DIM;
        let mut cursor = base;
        out[cursor] = 1.0; // present
        cursor += 1;

        for row in &p.played_tiles {
            for &played in row {
                out[cursor] = if played { 1.0 } else { 0.0 };
                cursor += 1;
            }
        }
        for r in 0..5 {
            let cnt = p.working_count[r];
            let col = p.working_color[r];
            if cnt > 0 && col.is_movable() {
                out[cursor + col as usize] = 1.0;
                out[cursor + 5] = cnt as f32 / (r + 1) as f32;
            }
            cursor += 6;
        }
        out[cursor] = p.trashed_tiles.len().min(7) as f32 / 7.0;
        cursor += 1;
        out[cursor] = p.score() as f32 / 100.0;
        cursor += 1;
        out[cursor] = if !game.is_finished()
            && (!has_table_tiles || start_taken)
            && game.start_player_idx() == p_idx
        {
            1.0
        } else {
            0.0
        };
        cursor += 1;
        out[cursor] = if has_table_tiles && game.curr_player_idx == p_idx {
            1.0
        } else {
            0.0
        };
    }

    let mut cursor = 4 * RAW_PLAYER_DIM;
    for f in &ct.factories {
        for &c in f {
            out[cursor] = c as f32 / 4.0;
            cursor += 1;
        }
    }
    for &c in &ct.center {
        out[cursor] = c as f32 / 10.0;
        cursor += 1;
    }
    out[cursor] = if has_table_tiles && game.is_start_token_available() {
        1.0
    } else {
        0.0
    };
    cursor += 1;
    for &c in &ct.bag {
        out[cursor] = c as f32 / 20.0;
        cursor += 1;
    }
    for &c in &ct.lid {
        out[cursor] = c as f32 / 20.0;
        cursor += 1;
    }
    out[cursor] = game.round_number() as f32 / 6.0;
    cursor += 1;
    out[cursor] = n as f32 / 4.0;
    debug_assert_eq!(cursor + 1, RAW_STATE_DIM);
    out
}

const BINARY_MAGIC: &[u8; 4] = b"BLAZ";
const BINARY_VERSION: u32 = 1;

/// Returns the embedded pure-raw Tri-Axial AlphaZero network
/// (`models/triaxial_winner.bin`), decoded once and shared across agents.
pub fn default_triaxial_net() -> Arc<TriAxialNet> {
    static MODEL: OnceLock<Arc<TriAxialNet>> = OnceLock::new();
    Arc::clone(MODEL.get_or_init(|| {
        let net = TriAxialNet::from_bytes(include_bytes!(
            "../../models/triaxial_winner.bin"
        ))
        .expect("embedded models/triaxial_winner.bin must be valid");
        Arc::new(net)
    }))
}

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

/// Fast branchless minimax rational `tanh(x)` (Eigen `ptanh_float`, `[13/12]`
/// Padé). Max abs error `< 3.6e-7` across all `f32`, zero libm calls, fully
/// SIMD-vectorizable.
#[inline(always)]
fn fast_tanh(x: f32) -> f32 {
    let xc = x.clamp(-9.0, 9.0);
    let x2 = xc * xc;
    let p = -2.760_768_5e-16_f32;
    let p = p.mul_add(x2, 2.000_188e-13);
    let p = p.mul_add(x2, -8.604_672e-11);
    let p = p.mul_add(x2, 5.122_297e-8);
    let p = p.mul_add(x2, 1.485_722_4e-5);
    let p = p.mul_add(x2, 6.372_619e-4);
    let p = p.mul_add(x2, 4.893_524_6e-3);
    let p = p * xc;

    let q = 1.198_258_4e-6_f32;
    let q = q.mul_add(x2, 1.185_347_1e-4);
    let q = q.mul_add(x2, 2.268_434_7e-3);
    let q = q.mul_add(x2, 4.893_525_3e-3);
    p / q
}

#[inline(always)]
fn gelu(x: f32) -> f32 {
    // Exact match for JAX `jax.nn.gelu(x, approximate=True)`
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + fast_tanh(SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)))
}

#[cfg(target_arch = "x86_64")]
mod avx2_kernels {
    use super::{COLOR_COL, gelu};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    /// 4-row-unrolled 8-wide AVX2+FMA matrix-vector multiply: `out = W * input + b`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn linear_forward(
        w: &[f32],
        b: &[f32],
        in_dim: usize,
        input: &[f32],
        out: &mut [f32],
    ) {
        let out_dim = b.len();
        assert_eq!(input.len(), in_dim);
        assert_eq!(out.len(), out_dim);
        assert_eq!(w.len(), out_dim * in_dim);

        let w_ptr = w.as_ptr();
        let x_ptr = input.as_ptr();
        let b_ptr = b.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let chunks8 = in_dim & !7;

        let mut r = 0usize;
        while r + 4 <= out_dim {
            let r0 = unsafe { w_ptr.add(r * in_dim) };
            let r1 = unsafe { w_ptr.add((r + 1) * in_dim) };
            let r2 = unsafe { w_ptr.add((r + 2) * in_dim) };
            let r3 = unsafe { w_ptr.add((r + 3) * in_dim) };

            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();

            let mut j = 0usize;
            while j < chunks8 {
                let xv = unsafe { _mm256_loadu_ps(x_ptr.add(j)) };
                a0 = _mm256_fmadd_ps(
                    unsafe { _mm256_loadu_ps(r0.add(j)) },
                    xv,
                    a0,
                );
                a1 = _mm256_fmadd_ps(
                    unsafe { _mm256_loadu_ps(r1.add(j)) },
                    xv,
                    a1,
                );
                a2 = _mm256_fmadd_ps(
                    unsafe { _mm256_loadu_ps(r2.add(j)) },
                    xv,
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    unsafe { _mm256_loadu_ps(r3.add(j)) },
                    xv,
                    a3,
                );
                j += 8;
            }

            let t01 = _mm256_hadd_ps(a0, a1);
            let t23 = _mm256_hadd_ps(a2, a3);
            let t0123 = _mm256_hadd_ps(t01, t23);
            let mut sums4 = _mm_add_ps(
                _mm256_castps256_ps128(t0123),
                _mm256_extractf128_ps::<1>(t0123),
            );
            sums4 = _mm_add_ps(sums4, unsafe { _mm_loadu_ps(b_ptr.add(r)) });

            if j < in_dim {
                let mut tmp = [0.0f32; 4];
                unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), sums4) };
                while j < in_dim {
                    let xv = unsafe { *x_ptr.add(j) };
                    tmp[0] = unsafe { *r0.add(j) }.mul_add(xv, tmp[0]);
                    tmp[1] = unsafe { *r1.add(j) }.mul_add(xv, tmp[1]);
                    tmp[2] = unsafe { *r2.add(j) }.mul_add(xv, tmp[2]);
                    tmp[3] = unsafe { *r3.add(j) }.mul_add(xv, tmp[3]);
                    j += 1;
                }
                unsafe {
                    _mm_storeu_ps(out_ptr.add(r), _mm_loadu_ps(tmp.as_ptr()))
                };
            } else {
                unsafe { _mm_storeu_ps(out_ptr.add(r), sums4) };
            }
            r += 4;
        }

        while r < out_dim {
            let row = unsafe { w_ptr.add(r * in_dim) };
            let mut a0 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j < chunks8 {
                let xv = unsafe { _mm256_loadu_ps(x_ptr.add(j)) };
                a0 = _mm256_fmadd_ps(
                    unsafe { _mm256_loadu_ps(row.add(j)) },
                    xv,
                    a0,
                );
                j += 8;
            }
            let mut sum = unsafe { hsum256_ps(a0) + *b_ptr.add(r) };
            while j < in_dim {
                sum = unsafe { (*row.add(j)).mul_add(*x_ptr.add(j), sum) };
                j += 1;
            }
            unsafe { *out_ptr.add(r) = sum };
            r += 1;
        }
    }

    /// 8-wide AVX2+FMA in-place GELU using Eigen's `[13/12]` rational `tanh`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gelu_inplace(buf: &mut [f32]) {
        let half = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);
        let c_sqrt = _mm256_set1_ps(0.797_884_6);
        let c_cubic = _mm256_set1_ps(0.044_715);
        let lo_clamp = _mm256_set1_ps(-9.0);
        let hi_clamp = _mm256_set1_ps(9.0);

        let a13 = _mm256_set1_ps(-2.760_768_5e-16);
        let a11 = _mm256_set1_ps(2.000_188e-13);
        let a9 = _mm256_set1_ps(-8.604_672e-11);
        let a7 = _mm256_set1_ps(5.122_297e-8);
        let a5 = _mm256_set1_ps(1.485_722_4e-5);
        let a3 = _mm256_set1_ps(6.372_619e-4);
        let a1 = _mm256_set1_ps(4.893_524_6e-3);

        let b6 = _mm256_set1_ps(1.198_258_4e-6);
        let b4 = _mm256_set1_ps(1.185_347_1e-4);
        let b2 = _mm256_set1_ps(2.268_434_7e-3);
        let b0 = _mm256_set1_ps(4.893_525_3e-3);

        let len = buf.len();
        let chunks8 = len & !7;
        let ptr = buf.as_mut_ptr();
        let mut i = 0usize;
        while i < chunks8 {
            let x = unsafe { _mm256_loadu_ps(ptr.add(i)) };
            let x2_in = _mm256_mul_ps(x, x);
            let inner = _mm256_mul_ps(
                c_sqrt,
                _mm256_fmadd_ps(_mm256_mul_ps(c_cubic, x2_in), x, x),
            );
            let xc = _mm256_min_ps(_mm256_max_ps(inner, lo_clamp), hi_clamp);
            let x2 = _mm256_mul_ps(xc, xc);

            let p = _mm256_fmadd_ps(a13, x2, a11);
            let p = _mm256_fmadd_ps(p, x2, a9);
            let p = _mm256_fmadd_ps(p, x2, a7);
            let p = _mm256_fmadd_ps(p, x2, a5);
            let p = _mm256_fmadd_ps(p, x2, a3);
            let p = _mm256_fmadd_ps(p, x2, a1);
            let p = _mm256_mul_ps(p, xc);

            let q = _mm256_fmadd_ps(b6, x2, b4);
            let q = _mm256_fmadd_ps(q, x2, b2);
            let q = _mm256_fmadd_ps(q, x2, b0);

            let th = _mm256_div_ps(p, q);
            let y =
                _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, th));
            unsafe { _mm256_storeu_ps(ptr.add(i), y) };
            i += 8;
        }
        while i < len {
            let v = unsafe { *ptr.add(i) };
            unsafe { *ptr.add(i) = gelu(v) };
            i += 1;
        }
    }

    /// Register-tiled 2-YMM-per-cell AVX2+FMA tri-axial mixing for `d_cell == 16`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn triaxial_mix_16(
        x_ln: &[f32],
        row_mix: &[f32],
        col_mix: &[f32],
        clr_mix: &[f32],
        r_msg: &mut [f32],
        c_msg: &mut [f32],
        d_msg: &mut [f32],
    ) {
        assert_eq!(x_ln.len(), 25 * 16);
        assert_eq!(r_msg.len(), 25 * 16);
        assert_eq!(c_msg.len(), 25 * 16);
        assert_eq!(d_msg.len(), 25 * 16);
        assert_eq!(row_mix.len(), 25);
        assert_eq!(col_mix.len(), 25);
        assert_eq!(clr_mix.len(), 25);

        let xp = x_ln.as_ptr();
        let rp = r_msg.as_mut_ptr();
        let cp = c_msg.as_mut_ptr();
        let dp = d_msg.as_mut_ptr();

        // Row mixing: r_msg[i, k] = sum_j x_ln[i, j] * row_mix[j, k]
        for i in 0..5 {
            let mut lo = [_mm256_setzero_ps(); 5];
            let mut hi = [_mm256_setzero_ps(); 5];
            for j in 0..5 {
                let x_off = (i * 5 + j) * 16;
                let xlo = unsafe { _mm256_loadu_ps(xp.add(x_off)) };
                let xhi = unsafe { _mm256_loadu_ps(xp.add(x_off + 8)) };
                for k in 0..5 {
                    let w = _mm256_set1_ps(row_mix[j * 5 + k]);
                    lo[k] = _mm256_fmadd_ps(xlo, w, lo[k]);
                    hi[k] = _mm256_fmadd_ps(xhi, w, hi[k]);
                }
            }
            for k in 0..5 {
                let dst_off = (i * 5 + k) * 16;
                unsafe {
                    _mm256_storeu_ps(rp.add(dst_off), lo[k]);
                    _mm256_storeu_ps(rp.add(dst_off + 8), hi[k]);
                }
            }
        }

        // Col mixing: c_msg[k, j] = sum_i x_ln[i, j] * col_mix[i, k]
        for j in 0..5 {
            let mut lo = [_mm256_setzero_ps(); 5];
            let mut hi = [_mm256_setzero_ps(); 5];
            for i in 0..5 {
                let x_off = (i * 5 + j) * 16;
                let xlo = unsafe { _mm256_loadu_ps(xp.add(x_off)) };
                let xhi = unsafe { _mm256_loadu_ps(xp.add(x_off + 8)) };
                for k in 0..5 {
                    let w = _mm256_set1_ps(col_mix[i * 5 + k]);
                    lo[k] = _mm256_fmadd_ps(xlo, w, lo[k]);
                    hi[k] = _mm256_fmadd_ps(xhi, w, hi[k]);
                }
            }
            for k in 0..5 {
                let dst_off = (k * 5 + j) * 16;
                unsafe {
                    _mm256_storeu_ps(cp.add(dst_off), lo[k]);
                    _mm256_storeu_ps(cp.add(dst_off + 8), hi[k]);
                }
            }
        }

        // Color-diagonal mixing
        for cols in &COLOR_COL {
            let mut lo = [_mm256_setzero_ps(); 5];
            let mut hi = [_mm256_setzero_ps(); 5];
            for (r, &src_c) in cols.iter().enumerate() {
                let x_off = (r * 5 + src_c) * 16;
                let xlo = unsafe { _mm256_loadu_ps(xp.add(x_off)) };
                let xhi = unsafe { _mm256_loadu_ps(xp.add(x_off + 8)) };
                for q in 0..5 {
                    let w = _mm256_set1_ps(clr_mix[r * 5 + q]);
                    lo[q] = _mm256_fmadd_ps(xlo, w, lo[q]);
                    hi[q] = _mm256_fmadd_ps(xhi, w, hi[q]);
                }
            }
            for (q, &dst_c) in cols.iter().enumerate() {
                let dst_off = (q * 5 + dst_c) * 16;
                unsafe {
                    _mm256_storeu_ps(dp.add(dst_off), lo[q]);
                    _mm256_storeu_ps(dp.add(dst_off + 8), hi[q]);
                }
            }
        }
    }
}

/// Controls how much of the 300-action policy head is computed during a forward pass.
#[derive(Clone, Copy)]
pub enum PolicyMode<'a> {
    /// Compute all 300 logits (for exact JAX parity & diagnostics).
    Full,
    /// Skip the policy head entirely (for round-end leaf evaluations in MCTS).
    None,
    /// Compute logits only for the provided deduplicated canonical legal actions.
    LegalOnly(&'a [(usize, Move)]),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearF32 {
    pub in_dim: usize,
    /// Row-major `(out_dim, in_dim)` weight matrix.
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl LinearF32 {
    #[inline(always)]
    pub fn out_dim(&self) -> usize {
        self.b.len()
    }

    #[inline(always)]
    fn forward_scalar(&self, input: &[f32], out: &mut [f32]) {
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
                sum = wij.mul_add(xj, sum);
            }
            *dst = sum;
        }
    }

    #[inline(always)]
    fn forward_impl<const USE_AVX2: bool>(
        &self,
        input: &[f32],
        out: &mut [f32],
    ) {
        #[cfg(target_arch = "x86_64")]
        if USE_AVX2 {
            // SAFETY: `USE_AVX2` is only `true` inside `evaluate_raw_avx2`,
            // which is gated by `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`.
            unsafe {
                avx2_kernels::linear_forward(
                    &self.w,
                    &self.b,
                    self.in_dim,
                    input,
                    out,
                );
            }
            return;
        }
        self.forward_scalar(input, out);
    }

    #[inline(always)]
    fn forward_gelu_impl<const USE_AVX2: bool>(
        &self,
        input: &[f32],
        out: &mut [f32],
    ) {
        self.forward_impl::<USE_AVX2>(input, out);
        #[cfg(target_arch = "x86_64")]
        if USE_AVX2 {
            // SAFETY: gated by AVX2+FMA dispatch.
            unsafe { avx2_kernels::gelu_inplace(out) };
            return;
        }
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
    #[inline(always)]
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

    /// Serializes the network into the compact lossless little-endian `f32`
    /// binary format (`BLAZ` v1).
    pub fn to_bytes(&self) -> Vec<u8> {
        fn w_u32(buf: &mut Vec<u8>, v: usize) {
            buf.extend_from_slice(&(v as u32).to_le_bytes());
        }
        fn w_f32s(buf: &mut Vec<u8>, xs: &[f32]) {
            for &x in xs {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        fn w_vec(buf: &mut Vec<u8>, xs: &[f32]) {
            w_u32(buf, xs.len());
            w_f32s(buf, xs);
        }
        fn w_lin(buf: &mut Vec<u8>, l: &LinearF32) {
            w_u32(buf, l.in_dim);
            w_u32(buf, l.b.len());
            w_f32s(buf, &l.w);
            w_f32s(buf, &l.b);
        }
        fn w_ln(buf: &mut Vec<u8>, ln: &LayerNormF32) {
            w_u32(buf, ln.g.len());
            w_f32s(buf, &ln.g);
            w_f32s(buf, &ln.b);
        }

        let mut buf = Vec::with_capacity(640 * 1024);
        buf.extend_from_slice(BINARY_MAGIC);
        buf.extend_from_slice(&BINARY_VERSION.to_le_bytes());
        w_u32(&mut buf, self.d_cell);
        w_u32(&mut buf, self.d_model);
        w_u32(&mut buf, self.d_fac);
        w_u32(&mut buf, self.d_pol);
        w_u32(&mut buf, self.num_heads);
        w_u32(&mut buf, self.board_blocks.len());
        w_u32(&mut buf, self.attn_blocks.len());

        w_lin(&mut buf, &self.cell_in);
        w_vec(&mut buf, &self.cell_pos);
        for blk in &self.board_blocks {
            w_ln(&mut buf, &blk.ln1);
            w_vec(&mut buf, &blk.row_mix);
            w_vec(&mut buf, &blk.col_mix);
            w_vec(&mut buf, &blk.clr_mix);
            w_lin(&mut buf, &blk.mix_proj);
            w_ln(&mut buf, &blk.ln2);
            w_lin(&mut buf, &blk.ff1);
            w_lin(&mut buf, &blk.ff2);
        }
        w_ln(&mut buf, &self.board_ln);
        w_lin(&mut buf, &self.board_flat_proj);
        w_lin(&mut buf, &self.player_fuse);
        w_lin(&mut buf, &self.player_val_head);

        w_lin(&mut buf, &self.fac1);
        w_lin(&mut buf, &self.fac2);
        w_lin(&mut buf, &self.center_enc);
        w_lin(&mut buf, &self.table_proj);

        w_vec(&mut buf, &self.slot_emb);
        w_lin(&mut buf, &self.fuse_tok);
        for blk in &self.attn_blocks {
            w_ln(&mut buf, &blk.ln1);
            w_lin(&mut buf, &blk.qkv);
            w_lin(&mut buf, &blk.proj);
            w_ln(&mut buf, &blk.ln2);
            w_lin(&mut buf, &blk.ff1);
            w_lin(&mut buf, &blk.ff2);
        }

        w_ln(&mut buf, &self.head_ln);
        w_lin(&mut buf, &self.head1);
        w_lin(&mut buf, &self.head2);

        w_lin(&mut buf, &self.pol_src_proj);
        w_vec(&mut buf, &self.pol_color_emb);
        w_vec(&mut buf, &self.pol_cnt_emb);
        w_lin(&mut buf, &self.pol_fit_proj);
        w_lin(&mut buf, &self.pol_cell_proj);
        w_lin(&mut buf, &self.pol_trash_proj);
        w_vec(&mut buf, &self.pol_row_bias);
        buf
    }

    /// Deserializes a network from the compact little-endian `f32` binary format.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        struct Reader<'a> {
            buf: &'a [u8],
            pos: usize,
        }
        impl<'a> Reader<'a> {
            fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
                let end =
                    self.pos.checked_add(n).ok_or("binary offset overflow")?;
                if end > self.buf.len() {
                    return Err("unexpected EOF in TriAxialNet binary".into());
                }
                let s = &self.buf[self.pos..end];
                self.pos = end;
                Ok(s)
            }
            fn u32(&mut self) -> Result<u32, String> {
                let b: [u8; 4] = self.take(4)?.try_into().unwrap();
                Ok(u32::from_le_bytes(b))
            }
            fn f32s(&mut self, len: usize) -> Result<Vec<f32>, String> {
                let raw =
                    self.take(len.checked_mul(4).ok_or("size overflow")?)?;
                let mut out = Vec::with_capacity(len);
                for chunk in raw.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*chunk));
                }
                Ok(out)
            }
            fn vec(&mut self) -> Result<Vec<f32>, String> {
                let len = self.u32()? as usize;
                self.f32s(len)
            }
            fn linear(&mut self) -> Result<LinearF32, String> {
                let in_dim = self.u32()? as usize;
                let out_dim = self.u32()? as usize;
                let w = self.f32s(
                    in_dim
                        .checked_mul(out_dim)
                        .ok_or("linear size overflow")?,
                )?;
                let b = self.f32s(out_dim)?;
                Ok(LinearF32 { in_dim, w, b })
            }
            fn ln(&mut self) -> Result<LayerNormF32, String> {
                let dim = self.u32()? as usize;
                let g = self.f32s(dim)?;
                let b = self.f32s(dim)?;
                Ok(LayerNormF32 { g, b })
            }
        }

        let mut r = Reader { buf: bytes, pos: 0 };
        if r.take(4)? != BINARY_MAGIC {
            return Err("invalid TriAxialNet binary magic".into());
        }
        let ver = r.u32()?;
        if ver != BINARY_VERSION {
            return Err(format!(
                "unsupported TriAxialNet binary version {ver}"
            ));
        }
        let d_cell = r.u32()? as usize;
        let d_model = r.u32()? as usize;
        let d_fac = r.u32()? as usize;
        let d_pol = r.u32()? as usize;
        let num_heads = r.u32()? as usize;
        let n_board = r.u32()? as usize;
        let n_attn = r.u32()? as usize;

        let cell_in = r.linear()?;
        let cell_pos = r.vec()?;
        let mut board_blocks = Vec::with_capacity(n_board);
        for _ in 0..n_board {
            board_blocks.push(TriAxialBlock {
                ln1: r.ln()?,
                row_mix: r.vec()?,
                col_mix: r.vec()?,
                clr_mix: r.vec()?,
                mix_proj: r.linear()?,
                ln2: r.ln()?,
                ff1: r.linear()?,
                ff2: r.linear()?,
            });
        }
        let board_ln = r.ln()?;
        let board_flat_proj = r.linear()?;
        let player_fuse = r.linear()?;
        let player_val_head = r.linear()?;

        let fac1 = r.linear()?;
        let fac2 = r.linear()?;
        let center_enc = r.linear()?;
        let table_proj = r.linear()?;

        let slot_emb = r.vec()?;
        let fuse_tok = r.linear()?;
        let mut attn_blocks = Vec::with_capacity(n_attn);
        for _ in 0..n_attn {
            attn_blocks.push(AttnBlock {
                ln1: r.ln()?,
                qkv: r.linear()?,
                proj: r.linear()?,
                ln2: r.ln()?,
                ff1: r.linear()?,
                ff2: r.linear()?,
            });
        }

        let head_ln = r.ln()?;
        let head1 = r.linear()?;
        let head2 = r.linear()?;

        let pol_src_proj = r.linear()?;
        let pol_color_emb = r.vec()?;
        let pol_cnt_emb = r.vec()?;
        let pol_fit_proj = r.linear()?;
        let pol_cell_proj = r.linear()?;
        let pol_trash_proj = r.linear()?;
        let pol_row_bias = r.vec()?;

        if r.pos != bytes.len() {
            return Err("trailing bytes in TriAxialNet binary".into());
        }

        let net = Self {
            d_cell,
            d_model,
            d_fac,
            d_pol,
            num_heads,
            cell_in,
            cell_pos,
            board_blocks,
            board_ln,
            board_flat_proj,
            player_fuse,
            player_val_head,
            fac1,
            fac2,
            center_enc,
            table_proj,
            slot_emb,
            fuse_tok,
            attn_blocks,
            head_ln,
            head1,
            head2,
            pol_src_proj,
            pol_color_emb,
            pol_cnt_emb,
            pol_fit_proj,
            pol_cell_proj,
            pol_trash_proj,
            pol_row_bias,
        };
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
        self.evaluate_game_with_policy_mode(game, scratch, PolicyMode::Full)
    }

    /// Evaluates a `GameState` reusing `scratch`, optionally skipping or
    /// restricting the policy head via [`PolicyMode`].
    pub fn evaluate_game_with_policy_mode(
        &self,
        game: &GameState,
        scratch: &mut TriAxialScratch,
        policy_mode: PolicyMode<'_>,
    ) -> PolicyValueOutput {
        let raw = extract_raw_state(game, game.curr_player_idx);
        self.evaluate_raw_with_policy_mode(&raw, scratch, policy_mode)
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
        self.evaluate_raw_with_policy_mode(x_raw, s, PolicyMode::Full)
    }

    /// Evaluates a raw 303-float state vector reusing `scratch` with the given
    /// [`PolicyMode`], automatically dispatching to AVX2+FMA when supported.
    pub fn evaluate_raw_with_policy_mode(
        &self,
        x_raw: &[f32; RAW_STATE_DIM],
        s: &mut TriAxialScratch,
        policy_mode: PolicyMode<'_>,
    ) -> PolicyValueOutput {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: feature support checked immediately above.
            return unsafe { self.evaluate_raw_avx2(x_raw, s, policy_mode) };
        }
        self.evaluate_raw_core::<false>(x_raw, s, policy_mode)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn evaluate_raw_avx2(
        &self,
        x_raw: &[f32; RAW_STATE_DIM],
        s: &mut TriAxialScratch,
        policy_mode: PolicyMode<'_>,
    ) -> PolicyValueOutput {
        self.evaluate_raw_core::<true>(x_raw, s, policy_mode)
    }

    #[inline(always)]
    fn evaluate_raw_core<const USE_AVX2: bool>(
        &self,
        x_raw: &[f32; RAW_STATE_DIM],
        s: &mut TriAxialScratch,
        policy_mode: PolicyMode<'_>,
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
                    self.cell_in.forward_impl::<USE_AVX2>(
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
                let mut mixed = false;
                #[cfg(target_arch = "x86_64")]
                if USE_AVX2 && d_cell == 16 {
                    // SAFETY: gated by AVX2+FMA dispatch.
                    unsafe {
                        avx2_kernels::triaxial_mix_16(
                            &s.x_ln,
                            &blk.row_mix,
                            &blk.col_mix,
                            &blk.clr_mix,
                            &mut s.r_msg,
                            &mut s.c_msg,
                            &mut s.d_msg,
                        );
                    }
                    mixed = true;
                }
                if !mixed {
                    // Row mixing: r_msg[i, k] = sum_j x_ln[i, j] * row_mix[j, k]
                    s.r_msg.fill(0.0);
                    for i in 0..5 {
                        for j in 0..5 {
                            let x_off = (i * 5 + j) * d_cell;
                            for k in 0..5 {
                                let w = blk.row_mix[j * 5 + k];
                                let dst_off = (i * 5 + k) * d_cell;
                                for d in 0..d_cell {
                                    s.r_msg[dst_off + d] +=
                                        s.x_ln[x_off + d] * w;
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
                                    s.c_msg[dst_off + d] +=
                                        s.x_ln[x_off + d] * w;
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
                                    s.d_msg[dst_off + d] +=
                                        s.x_ln[x_off + d] * w;
                                }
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
                    blk.mix_proj
                        .forward_impl::<USE_AVX2>(&s.cat4, &mut s.delta);
                    for d in 0..d_cell {
                        s.h[off + d] += s.delta[d];
                    }
                    blk.ln2.forward(
                        &s.h[off..off + d_cell],
                        &mut s.x_ln[off..off + d_cell],
                    );
                    blk.ff1.forward_gelu_impl::<USE_AVX2>(
                        &s.x_ln[off..off + d_cell],
                        &mut s.ff_mid,
                    );
                    blk.ff2.forward_impl::<USE_AVX2>(&s.ff_mid, &mut s.delta);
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

            self.board_flat_proj
                .forward_gelu_impl::<USE_AVX2>(&s.x_ln, &mut s.b_proj);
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
            self.player_fuse
                .forward_gelu_impl::<USE_AVX2>(&s.fuse_in, tok_dst);
            self.player_val_head
                .forward_impl::<USE_AVX2>(tok_dst, &mut p_vals[p]);
            p_strength[p] = raw_score[p] * 100.0 + p_vals[p][0];
        }

        // 2. Factory DeepSets + Center Encoder + Table Embedding.
        s.src_h.fill(0.0); // slot 0 = center, slots 1..10 = factories 0..9
        if !matches!(policy_mode, PolicyMode::None) {
            self.center_enc.forward_gelu_impl::<USE_AVX2>(
                &x_raw[center_start..center_start + 6],
                &mut s.src_h[0..d_fac],
            );
        }

        s.f_sum.fill(0.0);
        s.f_max.fill(0.0);
        for f in 0..9 {
            let f_slice = &x_raw[fac_start + f * 5..fac_start + (f + 1) * 5];
            let active = f_slice.iter().sum::<f32>() > 1e-6;
            if active {
                self.fac1
                    .forward_gelu_impl::<USE_AVX2>(f_slice, &mut s.fac_mid);
                let dst = &mut s.src_h[(f + 1) * d_fac..(f + 2) * d_fac];
                self.fac2.forward_gelu_impl::<USE_AVX2>(&s.fac_mid, dst);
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
        self.table_proj
            .forward_gelu_impl::<USE_AVX2>(&s.table_in, &mut s.table_emb);

        // 3. Cross-Player Self-Attention over active players 0..n.
        for p in 0..n {
            s.fuse_tok_in[0..d_model]
                .copy_from_slice(&s.p_tok[p * d_model..(p + 1) * d_model]);
            s.fuse_tok_in[d_model..2 * d_model].copy_from_slice(&s.table_emb);
            s.fuse_tok_in[2 * d_model] = p_vals[p][0];
            s.fuse_tok_in[2 * d_model + 1] = p_vals[p][1];
            let dst = &mut s.tok[p * d_model..(p + 1) * d_model];
            self.fuse_tok
                .forward_gelu_impl::<USE_AVX2>(&s.fuse_tok_in, dst);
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
                blk.qkv.forward_impl::<USE_AVX2>(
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
                blk.proj
                    .forward_impl::<USE_AVX2>(&s.attn_out, &mut s.proj_buf);
                let off = p * d_model;
                for d in 0..d_model {
                    s.tok[off + d] += s.proj_buf[d];
                }
                blk.ln2.forward(
                    &s.tok[off..off + d_model],
                    &mut s.ln_buf[off..off + d_model],
                );
                blk.ff1.forward_gelu_impl::<USE_AVX2>(
                    &s.ln_buf[off..off + d_model],
                    &mut s.attn_ff,
                );
                blk.ff2
                    .forward_impl::<USE_AVX2>(&s.attn_ff, &mut s.proj_buf);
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
            self.head1
                .forward_gelu_impl::<USE_AVX2>(&s.head_ln_out, &mut s.head_h);
            self.head2
                .forward_impl::<USE_AVX2>(&s.head_h, &mut s.head_out);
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

        let mut policy_logits = [0.0f32; ACTION_SPACE];
        if matches!(policy_mode, PolicyMode::None) {
            return PolicyValueOutput {
                policy_logits,
                win_probs,
                margins,
            };
        }

        // Build active bitmasks when computing only legal actions.
        let (active_srcs, active_dsts, active_sc, active_rows_by_sc): (
            u16,
            u32,
            u64,
            [u8; 50],
        ) = match policy_mode {
            PolicyMode::Full => {
                (0x3ff, 0x3fff_ffff, (1u64 << 50) - 1, [0x3f; 50])
            }
            PolicyMode::LegalOnly(legal) => {
                let mut srcs = 0u16;
                let mut dsts = 0u32;
                let mut sc_mask = 0u64;
                let mut rows_by_sc = [0u8; 50];
                for &(aid, _) in legal {
                    let src = aid / 30;
                    let rem = aid % 30;
                    let c = rem / 6;
                    let r = rem % 6;
                    srcs |= 1u16 << src;
                    dsts |= 1u32 << rem;
                    let sc_idx = src * 5 + c;
                    sc_mask |= 1u64 << sc_idx;
                    rows_by_sc[sc_idx] |= 1u8 << r;
                }
                (srcs, dsts, sc_mask, rows_by_sc)
            }
            PolicyMode::None => unreachable!(),
        };

        // 5. Permutation-Equivariant Bilinear Policy Head (300 logits for slot 0).
        for src in 0..10 {
            if (active_srcs & (1u16 << src)) != 0 {
                self.pol_src_proj.forward_impl::<USE_AVX2>(
                    &s.src_h[src * d_fac..(src + 1) * d_fac],
                    &mut s.src_base[src * d_pol..(src + 1) * d_pol],
                );
            }
        }

        // Destination queries Q[color 0..5][row 0..6][d_pol] + context-conditioned fit weights.
        let me_tok = &s.tok[0..d_model];
        let mut fit_w = [0.0f32; 4];
        self.pol_fit_proj
            .forward_impl::<USE_AVX2>(me_tok, &mut fit_w);

        let mut me_row_rem = [0.0f32; 5];
        for (r, rem_slot) in me_row_rem.iter_mut().enumerate() {
            let w_fill = x_raw[26 + r * 6 + 5];
            *rem_slot = ((1.0 - w_fill) * (r + 1) as f32).round();
        }
        let center_has_start = x_raw[center_start + 5];

        for (c, cols) in COLOR_COL.iter().enumerate() {
            for (r, &col) in cols.iter().enumerate() {
                if (active_dsts & (1u32 << (c * 6 + r))) == 0 {
                    continue;
                }
                let cell_off = (r * 5 + col) * d_cell;
                s.cell_q_in[0..d_cell]
                    .copy_from_slice(&s.h_me[cell_off..cell_off + d_cell]);
                s.cell_q_in[d_cell..].copy_from_slice(me_tok);
                let q_off = (c * 6 + r) * d_pol;
                self.pol_cell_proj.forward_gelu_impl::<USE_AVX2>(
                    &s.cell_q_in,
                    &mut s.dst_q[q_off..q_off + d_pol],
                );
            }
            if (active_dsts & (1u32 << (c * 6 + 5))) != 0 {
                s.trash_q_in[0..d_model].copy_from_slice(me_tok);
                for k in 0..5 {
                    s.trash_q_in[d_model + k] = if k == c { 1.0 } else { 0.0 };
                }
                let q_off = (c * 6 + 5) * d_pol;
                self.pol_trash_proj.forward_gelu_impl::<USE_AVX2>(
                    &s.trash_q_in,
                    &mut s.dst_q[q_off..q_off + d_pol],
                );
            }
        }

        let inv_sqrt_dpol = 1.0 / (d_pol as f32).sqrt();
        for src in 0..10 {
            if (active_srcs & (1u16 << src)) == 0 {
                continue;
            }
            let sb_off = src * d_pol;
            let start_grab = if src == 0 { center_has_start } else { 0.0 };
            for c in 0..5 {
                let sc_idx = src * 5 + c;
                if (active_sc & (1u64 << sc_idx)) == 0 {
                    continue;
                }
                let raw_cnt = if src == 0 {
                    (x_raw[center_start + c] * 10.0).round()
                } else {
                    (x_raw[fac_start + (src - 1) * 5 + c] * 4.0).round()
                };
                let cnt_bucket = (raw_cnt as usize).min(5);
                let ce_off = c * d_pol;
                let cb_off = cnt_bucket * d_pol;
                for d in 0..d_pol {
                    s.k_vec[d] = s.src_base[sb_off + d]
                        + self.pol_color_emb[ce_off + d]
                        + self.pol_cnt_emb[cb_off + d];
                }
                #[cfg(target_arch = "x86_64")]
                if USE_AVX2 {
                    // SAFETY: gated by AVX2+FMA dispatch.
                    unsafe { avx2_kernels::gelu_inplace(&mut s.k_vec) };
                } else {
                    for v in &mut s.k_vec {
                        *v = gelu(*v);
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for v in &mut s.k_vec {
                    *v = gelu(*v);
                }

                let rmask = active_rows_by_sc[sc_idx];
                for (r, &rem) in me_row_rem.iter().enumerate() {
                    if (rmask & (1u8 << r)) == 0 {
                        continue;
                    }
                    let q_off = (c * 6 + r) * d_pol;
                    let mut dot = 0.0f32;
                    for d in 0..d_pol {
                        dot = s.k_vec[d].mul_add(s.dst_q[q_off + d], dot);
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
                if (rmask & (1u8 << 5)) != 0 {
                    let q_off = (c * 6 + 5) * d_pol;
                    let mut dot = 0.0f32;
                    for d in 0..d_pol {
                        dot = s.k_vec[d].mul_add(s.dst_q[q_off + d], dot);
                    }
                    let fit_bonus =
                        fit_w[2] * (raw_cnt / 5.0) + fit_w[3] * start_grab;
                    policy_logits[src * 30 + c * 6 + 5] =
                        dot * inv_sqrt_dpol + self.pol_row_bias[5] + fit_bonus;
                }
            }
        }

        PolicyValueOutput {
            policy_logits,
            win_probs,
            margins,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn assert_outputs_bit_eq(a: &PolicyValueOutput, b: &PolicyValueOutput) {
        for (i, (&x, &y)) in
            a.policy_logits.iter().zip(&b.policy_logits).enumerate()
        {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "policy_logits[{i}] mismatch: {x} vs {y}"
            );
        }
        for i in 0..4 {
            assert_eq!(
                a.win_probs[i].to_bits(),
                b.win_probs[i].to_bits(),
                "win_probs[{i}] mismatch"
            );
            assert_eq!(
                a.margins[i].to_bits(),
                b.margins[i].to_bits(),
                "margins[{i}] mismatch"
            );
        }
    }

    /// Plays `gs` to the end of its current round and calls `finish_round()`.
    fn play_to_post_round(gs: &mut GameState) -> bool {
        loop {
            let mv = gs.canonical_legal_actions()[0].1;
            if gs.take_turn(&mv).unwrap() {
                break;
            }
        }
        gs.finish_round().unwrap()
    }

    #[test]
    fn embedded_triaxial_binary_roundtrip_and_malformed_rejection() {
        let embedded = include_bytes!("../../models/triaxial_winner.bin");
        let net = default_triaxial_net();
        let bytes = net.to_bytes();
        assert_eq!(bytes, embedded);

        // Lossless binary & JSON round-trip produce bit-identical inference outputs.
        let from_bin = TriAxialNet::from_bytes(&bytes).unwrap();
        let json = serde_json::to_string(&*net).unwrap();
        let from_json = TriAxialNet::from_json(&json).unwrap();
        assert_eq!(from_json.to_bytes(), embedded);

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        // Full-factory 4p state (all 9 factories populated) + post-round empty-table state.
        let mut gs4 =
            GameState::new(&["P0", "P1", "P2", "P3"], &mut rng).unwrap();
        gs4.start_round();
        assert_outputs_bit_eq(
            &net.evaluate_game(&gs4),
            &from_bin.evaluate_game(&gs4),
        );
        assert_outputs_bit_eq(
            &net.evaluate_game(&gs4),
            &from_json.evaluate_game(&gs4),
        );

        let done = play_to_post_round(&mut gs4);
        assert!(!done);
        let raw_post = extract_raw_state(&gs4, gs4.start_player_idx());
        assert_outputs_bit_eq(
            &net.evaluate_raw(&raw_post),
            &from_bin.evaluate_raw(&raw_post),
        );

        // Malformed binary payloads must return Err cleanly.
        assert!(TriAxialNet::from_bytes(&bytes[..3]).is_err());
        assert!(TriAxialNet::from_bytes(&bytes[..bytes.len() - 4]).is_err());
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(TriAxialNet::from_bytes(&bad_magic).is_err());
        let mut bad_ver = bytes.clone();
        bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(TriAxialNet::from_bytes(&bad_ver).is_err());
        let mut trailing = bytes;
        trailing.push(0);
        assert!(TriAxialNet::from_bytes(&trailing).is_err());
    }

    #[test]
    fn full_factory_mid_round_and_post_round_modes_scratch_and_simd_parity() {
        let net = default_triaxial_net();
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut shared_scratch = net.new_scratch();

        for n in [2usize, 3, 4] {
            let names: Vec<String> = (0..n).map(|i| format!("P{i}")).collect();
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            let mut gs = GameState::new(&refs, &mut rng).unwrap();
            gs.start_round();

            // 1. Full-factory opening state (5 / 7 / 9 full factories).
            let expected_facs = 2 * n + 1;
            let ct = gs.canonical_table_and_bags();
            assert_eq!(ct.num_nonempty, expected_facs);
            assert_eq!(
                ct.factories[..expected_facs]
                    .iter()
                    .flat_map(|f| f.iter())
                    .map(|&c| c as usize)
                    .sum::<usize>(),
                expected_facs * 4
            );

            // 2. Advance a few turns for a mid-round state, then finish round for post-round.
            let mut gs_mid = gs.clone();
            for _ in 0..3 {
                let mv = gs_mid.canonical_legal_actions()[0].1;
                if gs_mid.take_turn(&mv).unwrap() {
                    break;
                }
            }
            let mut gs_post = gs_mid.clone();
            assert!(!play_to_post_round(&mut gs_post));

            for (label, raw, legal_opt) in [
                (
                    "full-factory",
                    extract_raw_state(&gs, gs.curr_player_idx),
                    Some(gs.canonical_legal_actions()),
                ),
                (
                    "mid-round",
                    extract_raw_state(&gs_mid, gs_mid.curr_player_idx),
                    Some(gs_mid.canonical_legal_actions()),
                ),
                (
                    "post-round",
                    extract_raw_state(&gs_post, gs_post.start_player_idx()),
                    None,
                ),
            ] {
                if legal_opt.is_none() {
                    let table_start = 4 * RAW_PLAYER_DIM;
                    assert!(
                        raw[table_start..table_start + 51]
                            .iter()
                            .all(|&v| v == 0.0),
                        "{n}p {label}: table must be empty"
                    );
                    assert_eq!(raw[58], 1.0, "{n}p {label}: slot 0 is start");
                }

                // Fresh scratch vs reused shared scratch must be bit-identical.
                let fresh = net.evaluate_raw(&raw);
                let reused =
                    net.evaluate_raw_with_scratch(&raw, &mut shared_scratch);
                assert_outputs_bit_eq(&fresh, &reused);

                let wp_sum: f32 = fresh.win_probs[..n].iter().sum();
                assert!(
                    (wp_sum - 1.0).abs() < 1e-5,
                    "{n}p {label}: win_probs sum = {wp_sum}"
                );

                // PolicyMode::None matches value outputs.
                let val_only = net.evaluate_raw_with_policy_mode(
                    &raw,
                    &mut shared_scratch,
                    PolicyMode::None,
                );
                for p in 0..n {
                    assert!(
                        (fresh.win_probs[p] - val_only.win_probs[p]).abs()
                            < 1e-6
                    );
                    assert!(
                        (fresh.margins[p] - val_only.margins[p]).abs() < 1e-5
                    );
                }

                // PolicyMode::LegalOnly matches PolicyMode::Full on all legal actions.
                if let Some(legal) = legal_opt {
                    let partial = net.evaluate_raw_with_policy_mode(
                        &raw,
                        &mut shared_scratch,
                        PolicyMode::LegalOnly(&legal),
                    );
                    for p in 0..n {
                        assert!(
                            (fresh.win_probs[p] - partial.win_probs[p]).abs()
                                < 1e-6
                        );
                        assert!(
                            (fresh.margins[p] - partial.margins[p]).abs()
                                < 1e-5
                        );
                    }
                    for &(aid, _) in &legal {
                        assert!(
                            (fresh.policy_logits[aid]
                                - partial.policy_logits[aid])
                                .abs()
                                < 1e-5
                        );
                    }
                }

                // Scalar vs AVX2+FMA parity check.
                let mut scalar_scratch = net.new_scratch();
                let scalar_out = net.evaluate_raw_core::<false>(
                    &raw,
                    &mut scalar_scratch,
                    PolicyMode::Full,
                );
                for i in 0..ACTION_SPACE {
                    assert!(
                        (fresh.policy_logits[i] - scalar_out.policy_logits[i])
                            .abs()
                            < 1e-4,
                        "{n}p {label}: SIMD vs scalar logit[{i}] diff"
                    );
                }
                for p in 0..n {
                    assert!(
                        (fresh.win_probs[p] - scalar_out.win_probs[p]).abs()
                            < 1e-5
                    );
                    assert!(
                        (fresh.margins[p] - scalar_out.margins[p]).abs() < 1e-4
                    );
                }
            }
        }
    }

    #[test]
    fn factory_permutation_transposition_invariance() {
        let net = default_triaxial_net();
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let mut gs =
            GameState::new(&["P0", "P1", "P2", "P3"], &mut rng).unwrap();
        gs.start_round();

        // Reverse and rotate factory order in JSON wire representation
        // (comparing two JSON-deserialized states so `#[serde(skip)]` tile_bag matches).
        let json_str = serde_json::to_string(&gs).unwrap();
        let gs_base: GameState = serde_json::from_str(&json_str).unwrap();
        let mut v: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        let facs = v["factories"].as_array_mut().unwrap();
        facs.reverse();
        facs.rotate_left(3);
        let gs_perm: GameState = serde_json::from_value(v).unwrap();

        let raw_orig = extract_raw_state(&gs_base, gs_base.curr_player_idx);
        let raw_perm = extract_raw_state(&gs_perm, gs_perm.curr_player_idx);
        assert_eq!(raw_orig, raw_perm);

        assert_outputs_bit_eq(
            &net.evaluate_game(&gs_base),
            &net.evaluate_game(&gs_perm),
        );

        let acts_orig: Vec<usize> = gs_base
            .canonical_legal_actions()
            .into_iter()
            .map(|(aid, _)| aid)
            .collect();
        let acts_perm: Vec<usize> = gs_perm
            .canonical_legal_actions()
            .into_iter()
            .map(|(aid, _)| aid)
            .collect();
        assert_eq!(acts_orig, acts_perm);
    }

    #[test]
    fn extract_raw_state_encodes_players_table_and_bags() {
        let mut rng = ChaCha8Rng::from_seed([31; 32]);
        let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
        gs.start_round();
        let raw0 = extract_raw_state(&gs, 0);
        let raw1 = extract_raw_state(&gs, 1);
        assert_eq!(raw0.len(), RAW_STATE_DIM);
        assert_eq!(raw0[0], 1.0);
        assert_eq!(raw0[RAW_PLAYER_DIM], 1.0);
        assert_eq!(raw0[2 * RAW_PLAYER_DIM], 0.0);
        assert_eq!(raw0[3 * RAW_PLAYER_DIM], 0.0);
        assert_eq!(raw0[59] + raw0[RAW_PLAYER_DIM + 59], 1.0);
        assert_eq!(raw0[59], raw1[RAW_PLAYER_DIM + 59]);
        let fac_tiles: f32 = raw0[4 * RAW_PLAYER_DIM..4 * RAW_PLAYER_DIM + 45]
            .iter()
            .sum::<f32>()
            * 4.0;
        assert!((fac_tiles - 20.0).abs() < 1e-5);
        let bag_start = 4 * RAW_PLAYER_DIM + 45 + 6;
        let bag_tiles: f32 =
            raw0[bag_start..bag_start + 5].iter().sum::<f32>() * 20.0;
        assert!((bag_tiles - 80.0).abs() < 1e-5);
    }
}
