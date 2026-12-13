use crate::colors::Color;
use crate::game_state::GameState;
use crate::player_state::{
    PENALTIES, PlayerState, all_bonuses, played_column, score_tile,
};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

/// Evaluates a `GameState` (typically at the end of a round, after
/// `GameState::finish_round`) from the perspective of player `my_idx`.
pub trait ValueModel: Send + Sync {
    fn evaluate(&self, game: &GameState, my_idx: usize) -> f64;

    /// Evaluates `game` for all players (`0..game.players.len()`), allowing
    /// implementations to share per-state feature computation across players.
    fn evaluate_all(&self, game: &GameState) -> [f64; 4] {
        let mut out = [0.0; 4];
        for (p, slot) in out.iter_mut().take(game.players.len()).enumerate() {
            *slot = self.evaluate(game, p);
        }
        out
    }
}

impl ValueModel for Box<dyn ValueModel> {
    fn evaluate(&self, game: &GameState, my_idx: usize) -> f64 {
        (**self).evaluate(game, my_idx)
    }

    fn evaluate_all(&self, game: &GameState) -> [f64; 4] {
        (**self).evaluate_all(game)
    }
}

impl ValueModel for Arc<dyn ValueModel> {
    fn evaluate(&self, game: &GameState, my_idx: usize) -> f64 {
        (**self).evaluate(game, my_idx)
    }

    fn evaluate_all(&self, game: &GameState) -> [f64; 4] {
        (**self).evaluate_all(game)
    }
}

static DEFAULT_TRAINED_MODEL: OnceLock<Arc<dyn ValueModel>> = OnceLock::new();

/// Returns the embedded trained value model (`models/arena_winner.json`),
/// parsed once on first use and shared across agents via `Arc`.
pub fn default_trained_model() -> Arc<dyn ValueModel> {
    Arc::clone(DEFAULT_TRAINED_MODEL.get_or_init(|| {
        let spec: ValueModelSpec =
            serde_json::from_str(include_str!("../models/arena_winner.json"))
                .expect("embedded models/arena_winner.json must be valid JSON");
        Arc::from(spec.build().expect(
            "embedded models/arena_winner.json must match NUM_FEATURES",
        ))
    }))
}

/// Baseline value model: player's score plus projected end-of-game bonuses.
#[derive(Debug, Default, Clone, Copy)]
pub struct ScoreValueModel;

impl ValueModel for ScoreValueModel {
    fn evaluate(&self, game: &GameState, my_idx: usize) -> f64 {
        projected_score(game, &game.players[my_idx]) as f64
    }
}

/// Named indices into the non-terminal feature vector produced by
/// [`extract_features`].
#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feature {
    // --- Core score & relative standing ---
    /// `my_idx`'s score plus projected end-of-game bonuses.
    ProjectedScore = 0,
    /// `ProjectedScore` minus best opponent's projected score.
    ScoreMargin,
    /// Best opponent's projected score.
    MaxOppTotal,
    /// Average opponent projected score.
    AvgOppTotal,
    /// Separation between lead opponent and average opponent (`MaxOppTotal - AvgOppTotal`).
    LeadOppBias,
    /// Smooth bounded win margin: `tanh(ScoreMargin / 10.0)`.
    SmoothWinMargin,
    /// 1.0 if `my_idx` goes first next round, else 0.0.
    IsStartPlayer,
    /// Normalized turn-order advantage next round (1.0 = first, 0.0 = last).
    TurnAdvantage,

    // --- My wall / bonus progress ---
    /// Sum of `(4 - L1 distance to center)` for played tiles.
    CenterWeight,
    /// Sum of squared tile counts across incomplete columns.
    ColProgress,
    /// Sum of squared tile counts across incomplete colors.
    ColorProgress,
    /// Sum of squared tile counts across incomplete rows.
    MyRowProgress,
    /// Number of my columns with 4/5 tiles played.
    MyColsAt4,
    /// Number of my colors with 4/5 tiles played.
    MyColorsAt4,
    /// Number of my rows with 4/5 tiles played (one tile from ending game).
    MyRowsAt4,

    // --- My unfinished working rows ---
    /// Count of unfinished working rows needing only 1 tile to complete.
    NearlyFullCnt,
    /// Sum of `score_tile` potential for nearly-full unfinished working rows.
    NearlyFullPot,
    /// Count of unfinished working rows at least half full (needing >= 2 tiles).
    HalfFullCnt,
    /// Sum of `score_tile` potential for half-full unfinished working rows.
    HalfFullPot,
    /// Remaining tiles needed in thinly started (< half full) working rows.
    StuckRem,
    /// Sum of `working_count / row_capacity` across unfinished rows.
    WorkingFillRatio,
    /// Number of empty working rows (flexibility next round).
    OpenWorkingRows,
    /// Flexibility of empty working rows: sum of open wall colors per empty row.
    MyOpenSlotEfficiency,
    /// Extra adjacency points gained if all my unfinished rows score together.
    MyWorkingChainSynergy,

    // --- Public tile supply, contention & bonus ease ---
    /// Remaining public supply minus needed tiles across my unfinished rows.
    MyWorkingSupplyAdv,
    /// Opponent demand (unfinished rows) on the same colors as my unfinished rows.
    MyWorkingOppContention,
    /// Count of my unfinished rows that cannot be completed from remaining supply.
    MyDeadEndColors,
    /// Public supply advantage for colors where I have 3..=4 tiles on my wall.
    MyColorBonusSupplyAdv,
    /// Ease of finishing incomplete columns with >= 3 tiles (`sum 1 / missing_tile_cost`).
    MyColBonusEase,
    /// Ease of finishing incomplete colors with >= 3 tiles (`sum 1 / missing_tile_cost`).
    MyColorBonusEase,

    // --- Lead opponent threats ---
    /// Imminent bonus threat of lead opponent (`7*cols4 + 10*colors4 + 2*rows4`).
    LeadOppBonusThreat,
    /// Potential wall points in lead opponent's >= half-full unfinished rows.
    LeadOppWorkingPot,
    /// Remaining public supply minus needed tiles across lead opponent's unfinished rows.
    LeadWorkingSupplyAdv,
    /// Count of dead-end unfinished working rows for the lead opponent.
    LeadOppDeadEndColors,

    // --- Game phase & explicit interactions ---
    /// Current round number.
    RoundNumber,
    /// Number of players in the game (2, 3, or 4).
    NumPlayers,
    /// `early * CenterWeight` where `early = clamp(1 - round / 5, 0, 1)`.
    EarlyCenterWeight,
    /// `early * ColProgress`.
    EarlyColProgress,
    /// `early * ColorProgress`.
    EarlyColorProgress,
    /// `late * NearlyFullPot` where `late = clamp(round / 5, 0, 1)`.
    LateNearlyFullPot,
    /// `late * StuckRem`.
    LateStuckRem,
    /// `ScoreMargin * MyRowsAt4`.
    ScoreDiffXMyRows4,
    /// `ScoreMargin * max_opp_rows_at_4`.
    ScoreDiffXOppRows4,
    /// `tanh(ScoreMargin / 5.0)` when any player has a row at 4/5, else 0.0.
    EndgameWinSign,
    /// `(1.0 if 2p else 0.0) * MaxOppTotal`.
    TwoPlayerXOppTotal,
    /// `(1.0 if 2p else 0.0) * (LeadOppBonusThreat + LeadOppWorkingPot)`.
    TwoPlayerXOppThreats,

    // --- Mid-round table & turn-order features (all 0.0 post-round) ---
    /// Total playable tiles still remaining on factories + center this round.
    TableTilesRemaining,
    /// 1.0 if the start token is still available in the center, else 0.0.
    StartTokenOnTable,
    /// Count of my unfinished working rows completable from current table tiles.
    MyCompletableNowCnt,
    /// Sum of `score_tile` potential for my unfinished rows completable this round.
    MyCompletableNowPot,
    /// Remaining tiles needed in my unfinished rows that CANNOT be finished this round.
    MyUncompletableNowRem,
    /// Sum of `score_tile` potential for lead opponent's rows completable this round.
    LeadOppCompletableNowPot,
    /// Normalized turn order right now while table tiles remain (1.0 = acting now).
    TurnDistanceNow,
    /// Total playable tiles currently sitting in the center (0 post-round).
    CenterTilesTotal,
    /// Largest single-color tile group currently in the center (0 post-round).
    CenterMaxGroup,
    /// Count of non-empty factories remaining this round (0 post-round).
    NonEmptyFactories,
    /// Current floor-line tile count for `my_idx` (0 post-round; captures marginal trash penalty).
    MyTrashCountNow,
    /// Table tiles whose color cannot legally enter any of my unfinished working rows.
    MyPoisonTableTiles,
    /// Total empty slots left across my unfinished working rows right now (0 post-round).
    MyRemainingWorkingCap,
}

/// Number of features produced by [`extract_features`].
pub const NUM_FEATURES: usize = Feature::MyRemainingWorkingCap as usize + 1;

/// Length of the lossless raw state encoding produced by [`extract_raw_state`]:
/// - 4 player slots (rotated cyclically so `my_idx` is slot 0) × 60 floats:
///   `[present, wall(25), working_rows(5 × (color_onehot(5) + fill)), floor/7, score/100, is_start, is_curr_turn]`
/// - 9 canonically-sorted factories × 5 color counts (`/ 4.0`) = 45 floats
/// - center: 5 color counts (`/ 10.0`) + start token flag = 6 floats
/// - public tile memory: bag color counts (`/ 20.0`, 5) + box-lid color counts (`/ 20.0`, 5) = 10 floats
/// - global metadata: `round_number / 6.0`, `num_players / 4.0` = 2 floats
pub const RAW_PLAYER_DIM: usize = 60;
pub const RAW_STATE_DIM: usize = 4 * RAW_PLAYER_DIM + 9 * 5 + 6 + 10 + 2;
pub const HYBRID_STATE_DIM: usize = RAW_STATE_DIM + NUM_FEATURES;

/// Lossless, zero-feature-engineering state encoding from `my_idx`'s
/// perspective for "Bitter Lesson" neural architecture experiments.
pub fn extract_raw_state(
    game: &GameState,
    my_idx: usize,
) -> [f32; RAW_STATE_DIM] {
    let mut out = [0.0f32; RAW_STATE_DIM];
    let n = game.players.len();
    let (factories, center_counts, bag, lid) = game.raw_table_and_bags();
    let has_table_tiles = factories[0] != [0; 5] || center_counts != [0; 5];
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
    for f in &factories {
        for &c in f {
            out[cursor] = c as f32 / 4.0;
            cursor += 1;
        }
    }
    for &c in &center_counts {
        out[cursor] = c as f32 / 10.0;
        cursor += 1;
    }
    out[cursor] = if has_table_tiles && game.is_start_token_available() {
        1.0
    } else {
        0.0
    };
    cursor += 1;
    for &c in &bag {
        out[cursor] = c as f32 / 20.0;
        cursor += 1;
    }
    for &c in &lid {
        out[cursor] = c as f32 / 20.0;
        cursor += 1;
    }
    out[cursor] = game.round_number() as f32 / 6.0;
    cursor += 1;
    out[cursor] = n as f32 / 4.0;
    debug_assert_eq!(cursor + 1, RAW_STATE_DIM);
    out
}

/// Human-readable names corresponding to each [`Feature`] index.
pub const FEATURE_NAMES: [&str; NUM_FEATURES] = [
    "projected_score",
    "score_margin",
    "max_opp_total",
    "avg_opp_total",
    "lead_opp_bias",
    "smooth_win_margin",
    "is_start_player",
    "turn_advantage",
    "center_weight",
    "col_progress",
    "color_progress",
    "my_row_progress",
    "my_cols_at_4",
    "my_colors_at_4",
    "my_rows_at_4",
    "nearly_full_cnt",
    "nearly_full_pot",
    "half_full_cnt",
    "half_full_pot",
    "stuck_rem",
    "working_fill_ratio",
    "open_working_rows",
    "my_open_slot_efficiency",
    "my_working_chain_synergy",
    "my_working_supply_adv",
    "my_working_opp_contention",
    "my_dead_end_colors",
    "my_color_bonus_supply_adv",
    "my_col_bonus_ease",
    "my_color_bonus_ease",
    "lead_opp_bonus_threat",
    "lead_opp_working_pot",
    "lead_working_supply_adv",
    "lead_opp_dead_end_colors",
    "round_number",
    "num_players",
    "early_center_weight",
    "early_col_progress",
    "early_color_progress",
    "late_nearly_full_pot",
    "late_stuck_rem",
    "score_diff_x_my_rows4",
    "score_diff_x_opp_rows4",
    "endgame_win_sign",
    "two_player_x_opp_total",
    "two_player_x_opp_threats",
    "table_tiles_remaining",
    "start_token_on_table",
    "my_completable_now_cnt",
    "my_completable_now_pot",
    "my_uncompletable_now_rem",
    "lead_opp_completable_now_pot",
    "turn_distance_now",
    "center_tiles_total",
    "center_max_group",
    "non_empty_factories",
    "my_trash_count_now",
    "my_poison_table_tiles",
    "my_remaining_working_cap",
];

/// Exact terminal evaluation for a finished game: final score margin against
/// the best opponent, with a small tiebreak (`±0.5`) on completed horizontal
/// rows matching Azul's tie-breaking rule.
pub fn terminal_margin(game: &GameState, my_idx: usize) -> f64 {
    let me = &game.players[my_idx];
    let my_score = me.score();
    let best_opp = game
        .players
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != my_idx)
        .map(|(_, p)| (p.score(), p.num_full_rows()))
        .max();
    let Some((opp_score, opp_rows)) = best_opp else {
        return my_score as f64;
    };
    let margin = (my_score - opp_score) as f64;
    if my_score == opp_score {
        let my_rows = me.num_full_rows();
        if my_rows > opp_rows {
            0.5
        } else if my_rows < opp_rows {
            -0.5
        } else {
            0.0
        }
    } else {
        margin
    }
}

/// Virtual post-round snapshot of a player without mutating `GameState`.
///
/// Post-round (after `finish_round`), this is a no-op copy of `played_tiles`,
/// `working_count`, `working_color`, and `projected_score`. Mid-round, it
/// virtually places completed working rows onto the wall and applies current
/// floor-line penalties so `extract_features` works seamlessly at any ply.
#[derive(Clone, Copy)]
struct PlayerPreview {
    grid: [[bool; 5]; 5],
    working_count: [usize; 5],
    working_color: [Color; 5],
    proj_score: i32,
}

impl Default for PlayerPreview {
    fn default() -> Self {
        Self {
            grid: [[false; 5]; 5],
            working_count: [0; 5],
            working_color: [Color::Blank; 5],
            proj_score: 0,
        }
    }
}

fn preview_player(game: &GameState, p: &PlayerState) -> PlayerPreview {
    let mut grid = p.played_tiles;
    let mut working_count = p.working_count;
    let mut working_color = p.working_color;
    let mut round_score = 0i32;
    let mut any_changed = false;

    for row in 0..5 {
        if working_count[row] > row && working_color[row].is_movable() {
            let col = played_column(row, working_color[row]);
            grid[row][col] = true;
            round_score += score_tile(&grid, row, col);
            working_count[row] = 0;
            working_color[row] = Color::Blank;
            any_changed = true;
        }
    }
    if !p.trashed_tiles.is_empty() {
        let n = p.trashed_tiles.len().min(PENALTIES.len());
        round_score += PENALTIES[..n].iter().sum::<i32>();
        any_changed = true;
    }

    let proj_score = if any_changed {
        (p.score() + round_score).max(0) + all_bonuses(&grid)
    } else {
        projected_score(game, p)
    };
    PlayerPreview {
        grid,
        working_count,
        working_color,
        proj_score,
    }
}

#[derive(Clone, Copy, Default)]
struct BoardSummary {
    row_counts: [i32; 5],
    col_counts: [i32; 5],
    color_counts: [i32; 5],
    center_weight: i32,
    cols_at_4: i32,
    colors_at_4: i32,
    rows_at_4: i32,
}

fn summarize_grid(grid: &[[bool; 5]; 5]) -> BoardSummary {
    let mut row_counts = [0i32; 5];
    let mut col_counts = [0i32; 5];
    let mut color_counts = [0i32; 5];
    let mut center_weight = 0i32;
    for (r, row) in grid.iter().enumerate() {
        for (c, &played) in row.iter().enumerate() {
            if played {
                row_counts[r] += 1;
                col_counts[c] += 1;
                color_counts[(c + 5 - r) % 5] += 1;
                let l1 = (2 - r as i32).abs() + (2 - c as i32).abs();
                center_weight += 4 - l1;
            }
        }
    }
    let cols_at_4 = col_counts.iter().filter(|&&n| n == 4).count() as i32;
    let colors_at_4 = color_counts.iter().filter(|&&n| n == 4).count() as i32;
    let rows_at_4 = row_counts.iter().filter(|&&n| n == 4).count() as i32;
    BoardSummary {
        row_counts,
        col_counts,
        color_counts,
        center_weight,
        cols_at_4,
        colors_at_4,
        rows_at_4,
    }
}

fn sq_incomplete(counts: [i32; 5]) -> f64 {
    counts
        .into_iter()
        .filter(|&n| n < 5)
        .map(|n| (n * n) as f64)
        .sum()
}

/// Stack-allocated per-state summaries shared across all players when
/// evaluating a position (zero heap allocations).
struct SharedEvalContext {
    n_players: usize,
    previews: [PlayerPreview; 4],
    boards: [BoardSummary; 4],
    supply: [i32; 5],
    table_by_color: [usize; 5],
    table_total: usize,
    center_total: usize,
    center_max_group: usize,
    non_empty_factories: usize,
}

impl SharedEvalContext {
    fn new(game: &GameState) -> Self {
        let n_players = game.players.len();
        debug_assert!(n_players <= 4);
        let mut previews = [PlayerPreview::default(); 4];
        let mut boards = [BoardSummary::default(); 4];
        let mut used = [0i32; 5];
        for (i, p) in game.players.iter().enumerate() {
            let preview = preview_player(game, p);
            let board = summarize_grid(&preview.grid);
            for (u, &c) in used.iter_mut().zip(&board.color_counts) {
                *u += c;
            }
            for (&count, &color) in
                preview.working_count.iter().zip(&preview.working_color)
            {
                if count > 0 && color.is_movable() {
                    used[color as usize] += count as i32;
                }
            }
            previews[i] = preview;
            boards[i] = board;
        }
        let supply = used.map(|u| (20 - u).max(0));
        let (table_by_color, center_by_color, non_empty_factories) =
            game.table_summary();
        let table_total: usize = table_by_color.iter().sum();
        let center_total: usize = center_by_color.iter().sum();
        let center_max_group: usize =
            center_by_color.iter().copied().max().unwrap_or(0);
        Self {
            n_players,
            previews,
            boards,
            supply,
            table_by_color,
            table_total,
            center_total,
            center_max_group,
            non_empty_factories,
        }
    }
}

/// Extracts a fixed-size feature vector describing a mid-round or post-round
/// `GameState` from the perspective of player `my_idx`.
pub fn extract_features(
    game: &GameState,
    my_idx: usize,
) -> [f64; NUM_FEATURES] {
    let ctx = SharedEvalContext::new(game);
    extract_features_with_ctx(game, &ctx, my_idx)
}

fn extract_features_with_ctx(
    game: &GameState,
    ctx: &SharedEvalContext,
    my_idx: usize,
) -> [f64; NUM_FEATURES] {
    let n_players = ctx.n_players;
    let me = &ctx.previews[my_idx];
    let my_proj = me.proj_score;
    let my_board = &ctx.boards[my_idx];
    let supply = &ctx.supply;
    let table_by_color = &ctx.table_by_color;
    let table_total = ctx.table_total;
    let is_mid_round = table_total > 0;

    // Opponent summaries and lead opponent identification.
    let mut lead_opp_idx: Option<usize> = None;
    let mut max_opp_proj = i32::MIN;
    let mut opp_proj_sum = 0i32;
    let mut opp_count = 0usize;
    let mut max_opp_rows_at_4 = 0i32;
    let mut opp_color_demand = [0i32; 5];

    for i in 0..n_players {
        if i == my_idx {
            continue;
        }
        let p = &ctx.previews[i];
        let proj = p.proj_score;
        opp_proj_sum += proj;
        opp_count += 1;
        if proj > max_opp_proj {
            max_opp_proj = proj;
            lead_opp_idx = Some(i);
        }
        max_opp_rows_at_4 = max_opp_rows_at_4.max(ctx.boards[i].rows_at_4);
        for (r, (&count, &color)) in
            p.working_count.iter().zip(&p.working_color).enumerate()
        {
            if count > 0 && color.is_movable() {
                let rem = (r + 1).saturating_sub(count) as i32;
                opp_color_demand[color as usize] += rem;
            }
        }
    }

    let max_opp_total =
        if opp_count > 0 { max_opp_proj } else { my_proj } as f64;
    let avg_opp_total = if opp_count > 0 {
        opp_proj_sum as f64 / opp_count as f64
    } else {
        my_proj as f64
    };
    let score_margin = my_proj as f64 - max_opp_total;
    let lead_opp_bias = max_opp_total - avg_opp_total;
    let smooth_win_margin = (score_margin / 10.0).tanh();

    let start_taken = !game.is_start_token_available();
    let is_start_player = if !game.is_finished()
        && (!is_mid_round || start_taken)
        && game.start_player_idx() == my_idx
    {
        1.0
    } else {
        0.0
    };
    let turn_advantage = if n_players > 1 {
        let dist = (my_idx + n_players - game.start_player_idx()) % n_players;
        1.0 - dist as f64 / (n_players - 1) as f64
    } else {
        1.0
    };

    // My unfinished working-row analysis.
    let mut nearly_full_cnt = 0.0;
    let mut nearly_full_pot = 0.0;
    let mut half_full_cnt = 0.0;
    let mut half_full_pot = 0.0;
    let mut stuck_rem = 0.0;
    let mut working_fill_ratio = 0.0;
    let mut open_working_rows = 0.0;
    let mut open_slot_eff = 0.0;
    let mut my_working_supply_adv = 0.0;
    let mut my_working_opp_contention = 0.0;
    let mut my_dead_end_colors = 0.0;
    let mut my_completable_now_cnt = 0.0;
    let mut my_completable_now_pot = 0.0;
    let mut my_uncompletable_now_rem = 0.0;

    let mut unfinished_count = 0usize;
    let mut ind_working_pts = 0i32;
    let mut chain_grid = me.grid;
    let mut tog_working_pts = 0i32;

    for r in 0..5 {
        let count = me.working_count[r];
        let limit = r + 1;
        if count == 0 {
            open_working_rows += 1.0;
            open_slot_eff += (5 - my_board.row_counts[r]) as f64 / 5.0;
            continue;
        }
        let color = me.working_color[r];
        let rem = limit.saturating_sub(count);
        working_fill_ratio += count as f64 / limit as f64;

        if color.is_movable() {
            let col = played_column(r, color);
            let pot = score_tile(&me.grid, r, col);
            ind_working_pts += pot;
            chain_grid[r][col] = true;
            tog_working_pts += score_tile(&chain_grid, r, col);
            unfinished_count += 1;

            if rem == 1 {
                nearly_full_cnt += 1.0;
                nearly_full_pot += pot as f64;
            } else if rem >= 2 && count * 2 >= limit {
                half_full_cnt += 1.0;
                half_full_pot += pot as f64;
            } else if count * 2 < limit {
                stuck_rem += rem as f64;
            }

            let cidx = color as usize;
            let rem_i32 = rem as i32;
            my_working_supply_adv += (supply[cidx] - rem_i32) as f64;
            my_working_opp_contention += opp_color_demand[cidx] as f64;
            if supply[cidx] < rem_i32 {
                my_dead_end_colors += 1.0;
            }
            if is_mid_round {
                if table_by_color[cidx] >= rem {
                    my_completable_now_cnt += 1.0;
                    my_completable_now_pot += pot as f64;
                } else {
                    my_uncompletable_now_rem += rem as f64;
                }
            }
        }
    }
    let my_working_chain_synergy = if unfinished_count >= 2 {
        (tog_working_pts - ind_working_pts) as f64
    } else {
        0.0
    };

    // Column & color bonus ease and color-bonus supply advantage.
    let mut my_col_bonus_ease = 0.0;
    for col in 0..5 {
        let cnt = my_board.col_counts[col];
        if (3..5).contains(&cnt) {
            let mut cost = 0usize;
            for (r, row) in me.grid.iter().enumerate() {
                if !row[col] {
                    cost += r + 1;
                }
            }
            if cost > 0 {
                my_col_bonus_ease += 1.0 / cost as f64;
            }
        }
    }
    let mut my_color_bonus_ease = 0.0;
    let mut my_color_bonus_supply_adv = 0.0;
    for cidx in 0..5 {
        let cnt = my_board.color_counts[cidx];
        if (3..5).contains(&cnt) {
            let mut cost = 0usize;
            for r in 0..5 {
                let col = (cidx + r) % 5;
                if !me.grid[r][col] {
                    let already = if me.working_color[r] as usize == cidx {
                        me.working_count[r]
                    } else {
                        0
                    };
                    cost += (r + 1).saturating_sub(already);
                }
            }
            if cost > 0 {
                my_color_bonus_ease += 1.0 / cost as f64;
            }
            my_color_bonus_supply_adv += (supply[cidx] - cost as i32) as f64;
        }
    }

    // Lead opponent threats.
    let mut lead_opp_bonus_threat = 0.0;
    let mut lead_opp_working_pot = 0.0;
    let mut lead_working_supply_adv = 0.0;
    let mut lead_opp_dead_end_colors = 0.0;
    let mut lead_opp_completable_now_pot = 0.0;
    if let Some(lidx) = lead_opp_idx {
        let lead = &ctx.previews[lidx];
        let lb = &ctx.boards[lidx];
        lead_opp_bonus_threat =
            (7 * lb.cols_at_4 + 10 * lb.colors_at_4 + 2 * lb.rows_at_4) as f64;
        for r in 0..5 {
            let count = lead.working_count[r];
            let color = lead.working_color[r];
            if count > 0 && color.is_movable() {
                let limit = r + 1;
                let rem = limit.saturating_sub(count);
                let rem_i32 = rem as i32;
                let cidx = color as usize;
                let col = played_column(r, color);
                let pot = score_tile(&lead.grid, r, col) as f64;
                if count * 2 >= limit {
                    lead_opp_working_pot += pot;
                }
                lead_working_supply_adv += (supply[cidx] - rem_i32) as f64;
                if supply[cidx] < rem_i32 {
                    lead_opp_dead_end_colors += 1.0;
                }
                if is_mid_round && table_by_color[cidx] >= rem {
                    lead_opp_completable_now_pot += pot;
                }
            }
        }
    }

    // Phase & explicit interaction terms.
    let round_f = game.round_number() as f64;
    let late = (round_f / 5.0).clamp(0.0, 1.0);
    let early = 1.0 - late;
    let col_prog = sq_incomplete(my_board.col_counts);
    let color_prog = sq_incomplete(my_board.color_counts);
    let row_prog = sq_incomplete(my_board.row_counts);
    let center_w = my_board.center_weight as f64;
    let any_rows_at_4 = my_board.rows_at_4 > 0 || max_opp_rows_at_4 > 0;
    let endgame_win_sign = if any_rows_at_4 {
        (score_margin / 5.0).tanh()
    } else {
        0.0
    };
    let two_p = if n_players == 2 { 1.0 } else { 0.0 };
    let turn_distance_now = if is_mid_round && n_players > 1 {
        let dist = (my_idx + n_players - game.curr_player_idx) % n_players;
        1.0 - dist as f64 / (n_players - 1) as f64
    } else {
        0.0
    };

    let mut features = [0.0; NUM_FEATURES];
    features[Feature::ProjectedScore as usize] = my_proj as f64;
    features[Feature::ScoreMargin as usize] = score_margin;
    features[Feature::MaxOppTotal as usize] = max_opp_total;
    features[Feature::AvgOppTotal as usize] = avg_opp_total;
    features[Feature::LeadOppBias as usize] = lead_opp_bias;
    features[Feature::SmoothWinMargin as usize] = smooth_win_margin;
    features[Feature::IsStartPlayer as usize] = is_start_player;
    features[Feature::TurnAdvantage as usize] = turn_advantage;
    features[Feature::CenterWeight as usize] = center_w;
    features[Feature::ColProgress as usize] = col_prog;
    features[Feature::ColorProgress as usize] = color_prog;
    features[Feature::MyRowProgress as usize] = row_prog;
    features[Feature::MyColsAt4 as usize] = my_board.cols_at_4 as f64;
    features[Feature::MyColorsAt4 as usize] = my_board.colors_at_4 as f64;
    features[Feature::MyRowsAt4 as usize] = my_board.rows_at_4 as f64;
    features[Feature::NearlyFullCnt as usize] = nearly_full_cnt;
    features[Feature::NearlyFullPot as usize] = nearly_full_pot;
    features[Feature::HalfFullCnt as usize] = half_full_cnt;
    features[Feature::HalfFullPot as usize] = half_full_pot;
    features[Feature::StuckRem as usize] = stuck_rem;
    features[Feature::WorkingFillRatio as usize] = working_fill_ratio;
    features[Feature::OpenWorkingRows as usize] = open_working_rows;
    features[Feature::MyOpenSlotEfficiency as usize] = open_slot_eff;
    features[Feature::MyWorkingChainSynergy as usize] =
        my_working_chain_synergy;
    features[Feature::MyWorkingSupplyAdv as usize] = my_working_supply_adv;
    features[Feature::MyWorkingOppContention as usize] =
        my_working_opp_contention;
    features[Feature::MyDeadEndColors as usize] = my_dead_end_colors;
    features[Feature::MyColorBonusSupplyAdv as usize] =
        my_color_bonus_supply_adv;
    features[Feature::MyColBonusEase as usize] = my_col_bonus_ease;
    features[Feature::MyColorBonusEase as usize] = my_color_bonus_ease;
    features[Feature::LeadOppBonusThreat as usize] = lead_opp_bonus_threat;
    features[Feature::LeadOppWorkingPot as usize] = lead_opp_working_pot;
    features[Feature::LeadWorkingSupplyAdv as usize] = lead_working_supply_adv;
    features[Feature::LeadOppDeadEndColors as usize] = lead_opp_dead_end_colors;
    features[Feature::RoundNumber as usize] = round_f;
    features[Feature::NumPlayers as usize] = n_players as f64;
    features[Feature::EarlyCenterWeight as usize] = early * center_w;
    features[Feature::EarlyColProgress as usize] = early * col_prog;
    features[Feature::EarlyColorProgress as usize] = early * color_prog;
    features[Feature::LateNearlyFullPot as usize] = late * nearly_full_pot;
    features[Feature::LateStuckRem as usize] = late * stuck_rem;
    features[Feature::ScoreDiffXMyRows4 as usize] =
        score_margin * my_board.rows_at_4 as f64;
    features[Feature::ScoreDiffXOppRows4 as usize] =
        score_margin * max_opp_rows_at_4 as f64;
    features[Feature::EndgameWinSign as usize] = endgame_win_sign;
    features[Feature::TwoPlayerXOppTotal as usize] = two_p * max_opp_total;
    features[Feature::TwoPlayerXOppThreats as usize] =
        two_p * (lead_opp_bonus_threat + lead_opp_working_pot);
    let (my_trash_count_now, my_poison_table_tiles, my_remaining_working_cap) =
        if is_mid_round {
            let raw = &game.players[my_idx];
            let mut rem_cap = 0usize;
            let mut playable_mask = 0u8;
            for r in 0..5 {
                let cnt = raw.working_count[r];
                let limit = r + 1;
                if cnt >= limit {
                    continue;
                }
                rem_cap += limit - cnt;
                if cnt > 0 && raw.working_color[r].is_movable() {
                    playable_mask |= 1u8 << (raw.working_color[r] as usize);
                } else {
                    for cidx in 0..5 {
                        let col = (cidx + r) % 5;
                        if !raw.played_tiles[r][col] {
                            playable_mask |= 1u8 << cidx;
                        }
                    }
                }
            }
            let mut poison = 0usize;
            for (cidx, &tcount) in table_by_color.iter().enumerate() {
                if tcount > 0 && (playable_mask & (1u8 << cidx)) == 0 {
                    poison += tcount;
                }
            }
            (
                raw.trashed_tiles.len() as f64,
                poison as f64,
                rem_cap as f64,
            )
        } else {
            (0.0, 0.0, 0.0)
        };

    features[Feature::TableTilesRemaining as usize] = table_total as f64;
    features[Feature::StartTokenOnTable as usize] =
        if is_mid_round && game.is_start_token_available() {
            1.0
        } else {
            0.0
        };
    features[Feature::MyCompletableNowCnt as usize] = my_completable_now_cnt;
    features[Feature::MyCompletableNowPot as usize] = my_completable_now_pot;
    features[Feature::MyUncompletableNowRem as usize] =
        my_uncompletable_now_rem;
    features[Feature::LeadOppCompletableNowPot as usize] =
        lead_opp_completable_now_pot;
    features[Feature::TurnDistanceNow as usize] = turn_distance_now;
    features[Feature::CenterTilesTotal as usize] = if is_mid_round {
        ctx.center_total as f64
    } else {
        0.0
    };
    features[Feature::CenterMaxGroup as usize] = if is_mid_round {
        ctx.center_max_group as f64
    } else {
        0.0
    };
    features[Feature::NonEmptyFactories as usize] = if is_mid_round {
        ctx.non_empty_factories as f64
    } else {
        0.0
    };
    features[Feature::MyTrashCountNow as usize] = my_trash_count_now;
    features[Feature::MyPoisonTableTiles as usize] = my_poison_table_tiles;
    features[Feature::MyRemainingWorkingCap as usize] =
        my_remaining_working_cap;
    features
}

fn projected_score(game: &GameState, p: &PlayerState) -> i32 {
    if game.is_finished() {
        p.score()
    } else {
        p.score() + all_bonuses(&p.played_tiles)
    }
}

/// Linear value model over [`extract_features`]: `bias + dot(weights, features)`
/// on non-terminal states, and exact [`terminal_margin`] on finished games.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearValueModel {
    pub weights: Vec<f64>,
    pub bias: f64,
}

impl LinearValueModel {
    pub fn new(weights: Vec<f64>, bias: f64) -> Result<Self, String> {
        if weights.len() != NUM_FEATURES {
            return Err(format!(
                "LinearValueModel expected {NUM_FEATURES} weights, got {}.",
                weights.len()
            ));
        }
        Ok(Self { weights, bias })
    }
}

impl Default for LinearValueModel {
    fn default() -> Self {
        // Starter hand-tuned weights (preserved identical to v1 anchor_l3 for
        // apples-to-apples Elo comparisons across feature generations).
        let mut weights = vec![0.0; NUM_FEATURES];
        weights[Feature::ProjectedScore as usize] = 1.0;
        weights[Feature::ScoreMargin as usize] = 0.5;
        weights[Feature::IsStartPlayer as usize] = 1.5;
        weights[Feature::ColProgress as usize] = 0.15;
        weights[Feature::ColorProgress as usize] = 0.2;
        weights[Feature::MyRowProgress as usize] = 0.05;
        weights[Feature::CenterWeight as usize] = 0.15;
        weights[Feature::WorkingFillRatio as usize] = 0.5;
        weights[Feature::OpenWorkingRows as usize] = 0.25;
        Self { weights, bias: 0.0 }
    }
}

impl LinearValueModel {
    fn eval_features(&self, features: &[f64; NUM_FEATURES]) -> f64 {
        let dot: f64 =
            self.weights.iter().zip(features).map(|(w, x)| w * x).sum();
        self.bias + dot
    }
}

impl ValueModel for LinearValueModel {
    fn evaluate(&self, game: &GameState, my_idx: usize) -> f64 {
        if game.is_finished() {
            return terminal_margin(game, my_idx);
        }
        let features = extract_features(game, my_idx);
        self.eval_features(&features)
    }

    fn evaluate_all(&self, game: &GameState) -> [f64; 4] {
        let mut out = [0.0; 4];
        if game.is_finished() {
            for (p, slot) in out.iter_mut().take(game.players.len()).enumerate()
            {
                *slot = terminal_margin(game, p);
            }
            return out;
        }
        let ctx = SharedEvalContext::new(game);
        for (p, slot) in out.iter_mut().take(ctx.n_players).enumerate() {
            let features = extract_features_with_ctx(game, &ctx, p);
            *slot = self.eval_features(&features);
        }
        out
    }
}

/// A dense layer (`y = W x + b`) used by [`MlpValueModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenseLayer {
    pub in_dim: usize,
    /// Flat row-major weight matrix of length `out_dim * in_dim`, where
    /// `out_dim == biases.len()`.
    pub weights: Vec<f64>,
    pub biases: Vec<f64>,
}

impl DenseLayer {
    fn out_dim(&self) -> usize {
        self.biases.len()
    }

    fn forward_into(&self, input: &[f64], out: &mut [f64], relu: bool) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim());
        debug_assert_eq!(self.weights.len(), self.out_dim() * self.in_dim);
        for ((row, &bias), dst) in self
            .weights
            .chunks_exact(self.in_dim)
            .zip(&self.biases)
            .zip(out.iter_mut())
        {
            let mut sum = bias;
            for (&w, &x) in row.iter().zip(input) {
                sum += w * x;
            }
            *dst = if relu { sum.max(0.0) } else { sum };
        }
    }
}

/// Feed-forward MLP with ReLU hidden layers and a scalar linear output over
/// [`extract_features`] on non-terminal states, and exact [`terminal_margin`]
/// on finished games.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlpValueModel {
    pub layers: Vec<DenseLayer>,
}

impl MlpValueModel {
    pub fn new(layers: Vec<DenseLayer>) -> Result<Self, String> {
        if layers.is_empty() {
            return Err("MLP requires at least one layer.".to_string());
        }
        let first_in = layers[0].in_dim;
        if first_in != NUM_FEATURES
            && first_in != RAW_STATE_DIM
            && first_in != HYBRID_STATE_DIM
        {
            return Err(format!(
                "Layer 0 expected input dim {NUM_FEATURES}, {RAW_STATE_DIM}, or {HYBRID_STATE_DIM}, got {first_in}."
            ));
        }
        let mut expected_in = first_in;
        for (idx, layer) in layers.iter().enumerate() {
            if layer.in_dim != expected_in {
                return Err(format!(
                    "Layer {idx} expected input dim {expected_in}, got {}.",
                    layer.in_dim
                ));
            }
            if layer.biases.is_empty()
                || layer.weights.len() != layer.biases.len() * layer.in_dim
            {
                return Err(format!("Invalid dimensions in layer {idx}."));
            }
            expected_in = layer.out_dim();
        }
        if expected_in != 1 {
            return Err(format!(
                "Final MLP layer must have output dim 1, got {expected_in}."
            ));
        }
        Ok(Self { layers })
    }
}

impl MlpValueModel {
    fn eval_slice(&self, input: &[f64]) -> f64 {
        const STACK_CAP: usize = 384;
        let max_dim = self
            .layers
            .iter()
            .map(|l| l.out_dim())
            .max()
            .unwrap_or(1)
            .max(input.len());
        let last = self.layers.len() - 1;
        if max_dim <= STACK_CAP {
            let mut buf_a = [0.0; STACK_CAP];
            let mut buf_b = [0.0; STACK_CAP];
            buf_a[..input.len()].copy_from_slice(input);
            let mut cur_len = input.len();
            let mut use_a = true;
            for (idx, layer) in self.layers.iter().enumerate() {
                let out_dim = layer.out_dim();
                if use_a {
                    layer.forward_into(
                        &buf_a[..cur_len],
                        &mut buf_b[..out_dim],
                        idx < last,
                    );
                } else {
                    layer.forward_into(
                        &buf_b[..cur_len],
                        &mut buf_a[..out_dim],
                        idx < last,
                    );
                }
                cur_len = out_dim;
                use_a = !use_a;
            }
            if use_a { buf_a[0] } else { buf_b[0] }
        } else {
            let mut cur = input.to_vec();
            for (idx, layer) in self.layers.iter().enumerate() {
                let mut next = vec![0.0; layer.out_dim()];
                layer.forward_into(&cur, &mut next, idx < last);
                cur = next;
            }
            cur[0]
        }
    }

    fn eval_raw(&self, game: &GameState, my_idx: usize) -> f64 {
        let raw = extract_raw_state(game, my_idx);
        let input = raw.map(f64::from);
        self.eval_slice(&input)
    }

    fn eval_hybrid(
        &self,
        game: &GameState,
        ctx: &SharedEvalContext,
        my_idx: usize,
    ) -> f64 {
        let raw = extract_raw_state(game, my_idx);
        let feat = extract_features_with_ctx(game, ctx, my_idx);
        let mut input = [0.0f64; HYBRID_STATE_DIM];
        for (dst, &v) in input[..RAW_STATE_DIM].iter_mut().zip(&raw) {
            *dst = f64::from(v);
        }
        input[RAW_STATE_DIM..].copy_from_slice(&feat);
        self.eval_slice(&input)
    }
}

impl ValueModel for MlpValueModel {
    fn evaluate(&self, game: &GameState, my_idx: usize) -> f64 {
        if game.is_finished() {
            return terminal_margin(game, my_idx);
        }
        match self.layers[0].in_dim {
            RAW_STATE_DIM => self.eval_raw(game, my_idx),
            HYBRID_STATE_DIM => {
                let ctx = SharedEvalContext::new(game);
                self.eval_hybrid(game, &ctx, my_idx)
            }
            _ => {
                let features = extract_features(game, my_idx);
                self.eval_slice(&features)
            }
        }
    }

    fn evaluate_all(&self, game: &GameState) -> [f64; 4] {
        let mut out = [0.0; 4];
        if game.is_finished() {
            for (p, slot) in out.iter_mut().take(game.players.len()).enumerate()
            {
                *slot = terminal_margin(game, p);
            }
            return out;
        }
        match self.layers[0].in_dim {
            RAW_STATE_DIM => {
                for (p, slot) in
                    out.iter_mut().take(game.players.len()).enumerate()
                {
                    *slot = self.eval_raw(game, p);
                }
            }
            HYBRID_STATE_DIM => {
                let ctx = SharedEvalContext::new(game);
                for (p, slot) in out.iter_mut().take(ctx.n_players).enumerate()
                {
                    *slot = self.eval_hybrid(game, &ctx, p);
                }
            }
            _ => {
                let ctx = SharedEvalContext::new(game);
                for (p, slot) in out.iter_mut().take(ctx.n_players).enumerate()
                {
                    let features = extract_features_with_ctx(game, &ctx, p);
                    *slot = self.eval_slice(&features);
                }
            }
        }
        out
    }
}

/// Serializable specification for constructing any [`ValueModel`] from JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ValueModelSpec {
    Score,
    Linear(LinearValueModel),
    Mlp(MlpValueModel),
}

impl ValueModelSpec {
    pub fn build(self) -> Result<Box<dyn ValueModel>, String> {
        match self {
            ValueModelSpec::Score => Ok(Box::new(ScoreValueModel)),
            ValueModelSpec::Linear(model) => {
                Ok(Box::new(LinearValueModel::new(model.weights, model.bias)?))
            }
            ValueModelSpec::Mlp(model) => {
                Ok(Box::new(MlpValueModel::new(model.layers)?))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colors::Color;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn score_and_linear_value_models_evaluate_post_round_state() {
        let mut rng = ChaCha8Rng::from_seed([11; 32]);
        let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
        gs.players[0].add_tiles(0, Color::Blue, 1).unwrap();
        gs.players[0].score_round().unwrap();

        assert_eq!(ScoreValueModel.evaluate(&gs, 0), 1.0);
        assert_eq!(ScoreValueModel.evaluate(&gs, 1), 0.0);

        let linear = LinearValueModel::default();
        assert!(linear.evaluate(&gs, 0) > linear.evaluate(&gs, 1));
    }

    #[test]
    fn terminal_margin_breaks_score_ties_by_full_rows() {
        let mut rng = ChaCha8Rng::from_seed([13; 32]);
        let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
        // Both score 7: player 0 has a full row (5 tile pts + 2 row bonus),
        // player 1 has a full column (7 col bonus, 0 full rows).
        gs.players[0].played_tiles[0] = [true, true, true, true, false];
        gs.players[0].add_tiles(0, Color::Purple, 1).unwrap();
        gs.players[0].score_round().unwrap();
        gs.players[0].score_bonuses();
        for row in &mut gs.players[1].played_tiles {
            row[0] = true;
        }
        gs.players[1].score_bonuses();

        assert!(gs.is_finished());
        assert_eq!(gs.players[0].score(), 7);
        assert_eq!(gs.players[1].score(), 7);
        assert_eq!(terminal_margin(&gs, 0), 0.5);
        assert_eq!(terminal_margin(&gs, 1), -0.5);
    }

    #[test]
    fn v2_features_capture_supply_synergy_and_threats() {
        let mut rng = ChaCha8Rng::from_seed([14; 32]);
        let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();

        // Player 0 has two adjacent unfinished working rows in col 1:
        // row 1 (Purple -> col (4+1)%5 = 0? Wait: Orange=1, row 1 -> col 2; Blue=0, row 1 -> col 1).
        // row 1 Blue -> col 1 (1/2 = nearly full, rem=1)
        // row 2 Purple -> col (4+2)%5 = 1 (2/3 = nearly full, rem=1, adjacent to (1,1)!)
        gs.players[0].working_count[1] = 1;
        gs.players[0].working_color[1] = Color::Blue;
        gs.players[0].working_count[2] = 2;
        gs.players[0].working_color[2] = Color::Purple;
        // Player 0 has a thinly started row 4 (1/5 -> stuck_rem = 4).
        gs.players[0].working_count[4] = 1;
        gs.players[0].working_color[4] = Color::Red;

        // Player 1 has 4 tiles in row 0 (imminent game end) and wants Blue too.
        gs.players[1].played_tiles[0] = [true, true, true, true, false];
        gs.players[1].working_count[3] = 2;
        gs.players[1].working_color[3] = Color::Blue; // rem = 2

        let f = extract_features(&gs, 0);
        assert_eq!(f[Feature::NearlyFullCnt as usize], 2.0);
        assert_eq!(f[Feature::StuckRem as usize], 4.0);
        // Together (1,1) and (2,1) score 1 + 2 = 3 vs individually 1 + 1 = 2 -> synergy = 1.
        assert_eq!(f[Feature::MyWorkingChainSynergy as usize], 1.0);
        // Opponent needs 2 Blue tiles, contending with our row 1 Blue.
        assert_eq!(f[Feature::MyWorkingOppContention as usize], 2.0);
        // Lead opponent has 1 row at 4/5 -> bonus threat = 2.0.
        assert_eq!(f[Feature::LeadOppBonusThreat as usize], 2.0);
        assert_eq!(f[Feature::TwoPlayerXOppThreats as usize], 2.0 + 1.0);
    }

    #[test]
    fn mlp_value_model_validates_and_evaluates() {
        assert!(MlpValueModel::new(vec![]).is_err());

        let hidden = DenseLayer {
            in_dim: NUM_FEATURES,
            weights: vec![0.0; 2 * NUM_FEATURES],
            biases: vec![1.0, -2.0],
        };
        let out = DenseLayer {
            in_dim: 2,
            weights: vec![3.0, 10.0],
            biases: vec![0.5],
        };
        let mlp = MlpValueModel::new(vec![hidden, out]).unwrap();

        let mut rng = ChaCha8Rng::from_seed([12; 32]);
        let gs = GameState::new(&["A", "B"], &mut rng).unwrap();
        // Hidden ReLU outputs [1.0, 0.0] -> output 3.0 * 1.0 + 10.0 * 0.0 + 0.5 = 3.5.
        assert_eq!(mlp.evaluate(&gs, 0), 3.5);
    }

    #[test]
    fn value_model_spec_roundtrips_json() {
        let spec = ValueModelSpec::Linear(LinearValueModel::default());
        let json = serde_json::to_string(&spec).unwrap();
        assert!(json.contains(r#""type":"linear""#));
        let parsed: ValueModelSpec = serde_json::from_str(&json).unwrap();
        let _model = parsed.build().unwrap();
    }

    #[test]
    fn mid_round_features_preview_completed_rows_and_zero_post_round() {
        let mut rng = ChaCha8Rng::from_seed([15; 32]);
        let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
        gs.start_round();
        // Give player 0 a completed row 0 (1 pt) and 1 trashed tile (-1 pt -> 0 net)
        // plus completed row 1 (2 pts adjacent -> 1 net).
        gs.players[0].working_count[0] = 1;
        gs.players[0].working_color[0] = Color::Blue; // (0, 0) -> 1 pt
        gs.players[0].working_count[1] = 2;
        gs.players[0].working_color[1] = Color::Purple; // (1, 0) -> 2 pts
        gs.players[0].send_to_trash(Color::Start, 1); // -1 pt

        let f_mid = extract_features(&gs, 0);
        assert_eq!(f_mid[Feature::ProjectedScore as usize], 2.0);
        assert_eq!(f_mid[Feature::TableTilesRemaining as usize], 20.0);
        assert_eq!(f_mid[Feature::StartTokenOnTable as usize], 1.0);
        assert_eq!(f_mid[Feature::NonEmptyFactories as usize], 5.0);
        assert_eq!(f_mid[Feature::CenterTilesTotal as usize], 0.0);
        assert_eq!(f_mid[Feature::CenterMaxGroup as usize], 0.0);
        assert_eq!(f_mid[Feature::MyTrashCountNow as usize], 1.0);
        // Rows 0 and 1 are completed, leaving rows 2 (3) + 3 (4) + 4 (5) = 12 open slots.
        assert_eq!(f_mid[Feature::MyRemainingWorkingCap as usize], 12.0);
        assert_eq!(f_mid[Feature::MyPoisonTableTiles as usize], 0.0);
        let expected_turn = if gs.curr_player_idx == 0 { 1.0 } else { 0.0 };
        assert_eq!(f_mid[Feature::TurnDistanceNow as usize], expected_turn);

        // Take a factory move so tiles enter the center and check center features.
        let mv = gs.valid_moves()[0];
        gs.take_turn(&mv).unwrap();
        let f_after = extract_features(&gs, 0);
        assert_eq!(f_after[Feature::NonEmptyFactories as usize], 4.0);
        assert!(
            f_after[Feature::CenterMaxGroup as usize]
                <= f_after[Feature::CenterTilesTotal as usize]
        );

        // Post-round (after emptying table), all mid-round features must be 0.
        let gs_post = GameState::new(&["A", "B"], &mut rng).unwrap();
        let f_post = extract_features(&gs_post, 0);
        for idx in Feature::TableTilesRemaining as usize..NUM_FEATURES {
            assert_eq!(
                f_post[idx], 0.0,
                "feature {} not zero post-round",
                FEATURE_NAMES[idx]
            );
        }
    }

    #[test]
    fn evaluate_all_matches_evaluate_for_linear_and_mlp() {
        let mut rng = ChaCha8Rng::from_seed([29; 32]);
        let mut gs = GameState::new(&["A", "B", "C", "D"], &mut rng).unwrap();
        gs.start_round();
        for _ in 0..5 {
            let mv = gs.valid_moves()[0];
            if gs.take_turn(&mv).unwrap() {
                break;
            }
        }
        let lin = LinearValueModel::default();
        let lin_all = lin.evaluate_all(&gs);
        for (p, &v) in lin_all.iter().enumerate() {
            assert!((v - lin.evaluate(&gs, p)).abs() < 1e-12);
        }

        let hidden = DenseLayer {
            in_dim: NUM_FEATURES,
            weights: (0..8 * NUM_FEATURES)
                .map(|i| ((i % 7) as f64 - 3.0) * 0.1)
                .collect(),
            biases: vec![0.1, -0.2, 0.3, 0.0, -0.1, 0.2, 0.4, -0.5],
        };
        let out = DenseLayer {
            in_dim: 8,
            weights: vec![0.5, -0.3, 0.7, 0.2, -0.4, 0.6, -0.1, 0.8],
            biases: vec![-0.25],
        };
        let mlp = MlpValueModel::new(vec![hidden, out]).unwrap();
        let mlp_all = mlp.evaluate_all(&gs);
        for (p, &v) in mlp_all.iter().enumerate() {
            assert!((v - mlp.evaluate(&gs, p)).abs() < 1e-12);
        }
    }

    #[test]
    fn extract_raw_state_encodes_players_table_and_bags() {
        let mut rng = ChaCha8Rng::from_seed([31; 32]);
        let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
        gs.start_round();
        let raw0 = extract_raw_state(&gs, 0);
        let raw1 = extract_raw_state(&gs, 1);
        assert_eq!(raw0.len(), RAW_STATE_DIM);
        // First 2 player slots present, slots 2 and 3 empty.
        assert_eq!(raw0[0], 1.0);
        assert_eq!(raw0[RAW_PLAYER_DIM], 1.0);
        assert_eq!(raw0[2 * RAW_PLAYER_DIM], 0.0);
        assert_eq!(raw0[3 * RAW_PLAYER_DIM], 0.0);
        // Exactly one player has is_current_turn = 1.0; perspectives swap slots 0 and 1.
        assert_eq!(raw0[59] + raw0[RAW_PLAYER_DIM + 59], 1.0);
        assert_eq!(raw0[59], raw1[RAW_PLAYER_DIM + 59]);
        // 5 factories * 4 tiles = 20 tiles on table -> sum of factory slots * 4 == 20.
        let fac_tiles: f32 = raw0[4 * RAW_PLAYER_DIM..4 * RAW_PLAYER_DIM + 45]
            .iter()
            .sum::<f32>()
            * 4.0;
        assert!((fac_tiles - 20.0).abs() < 1e-5);
        // 80 tiles left in bag -> sum of bag slots * 20 == 80.
        let bag_start = 4 * RAW_PLAYER_DIM + 45 + 6;
        let bag_tiles: f32 =
            raw0[bag_start..bag_start + 5].iter().sum::<f32>() * 20.0;
        assert!((bag_tiles - 80.0).abs() < 1e-5);
    }
}
