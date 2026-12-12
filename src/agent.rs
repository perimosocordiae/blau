use crate::game_state::{GameState, TwoPlayerRoundKey};
use crate::player_move::Move;
use crate::player_state::played_column;
use crate::value_model::{LinearValueModel, ScoreValueModel, ValueModel};
use rand::seq::IndexedRandom;
use std::collections::HashMap;

pub fn create_agent(difficulty: usize) -> Box<dyn Agent + Send + Sync> {
    match difficulty {
        0 => Box::<GreedyAgent>::default(),
        1 => Box::new(RoundPlanningAgent::new(6, 0)),
        2 => Box::new(RoundPlanningAgent::new(6, 1)),
        _ => Box::new(RoundPlanningAgent::with_value_model(
            6,
            1,
            LinearValueModel::default(),
        )),
    }
}

pub trait Agent {
    fn choose_action(&self, game: &GameState) -> Move;
}

pub struct RandomAgent {}
impl Agent for RandomAgent {
    fn choose_action(&self, game: &GameState) -> Move {
        let moves = game.valid_moves();
        let mut rng = rand::rng();
        if let Some(m) = moves.choose(&mut rng) {
            *m
        } else {
            panic!("No moves to choose from! GameState: {:?}", game);
        }
    }
}

#[derive(Debug)]
pub struct GreedyAgent {
    // Value to place on taking the "1st" token, aside from the trash penalty.
    first_player_bias: i32,
    // Value to place on adding tiles to a fresh working row.
    new_row_bias: i32,
    // Value to place on fresh working row size.
    new_row_bias_factor: i32,
    // Value to place on taking from the center, rather than a factory.
    center_bias: i32,
    // Value to place on the number of tiles taken.
    num_tiles_bias: i32,
    // Value to place on playing colors in the middle of the board.
    middle_bias: i32,
    // Value to place on making progress towards completing a column.
    column_progress_bias: i32,
    // Value to place on making progress towards completing a color set.
    color_progress_bias: i32,
    // Value to place on completing a row.
    row_complete_bias: i32,
    // Penalty for attempting to complete a row that is impossible to finish.
    impossible_row_penalty: i32,
    // Value to place on hypothetical row completion.
    potential_row_bias: i32,
}

impl Agent for GreedyAgent {
    fn choose_action(&self, game: &GameState) -> Move {
        let ctx = TurnContext::new(game);
        let mut best: Option<(Move, (i32, i32))> = None;
        game.for_each_unique_valid_move_with_count(|m, num_tiles| {
            let score = self.score_move(game, &ctx, &m, num_tiles);
            if best.is_none_or(|(_, best_score)| score >= best_score) {
                best = Some((m, score));
            }
        });
        best.map(|(m, _)| m).unwrap_or_else(|| {
            panic!("No moves to choose from! GameState: {:?}", game)
        })
    }
}

/// Precomputed turn-invariant state for the current player and board.
///
/// Built once per turn and reused across every candidate move scored by
/// `GreedyAgent::score_move`, avoiding repeated factory/grid scans and
/// completed-row bonus simulations inside the rollout hot loop.
struct TurnContext {
    prev_score: i32,
    base_trashed: usize,
    start_token_available: bool,
    remaining_by_color: [usize; 5],
    col_progress_sq: [i32; 5],
    color_progress_sq: [i32; 5],
    completed_grid: [[bool; 5]; 5],
    completed_round_score: i32,
    completed_bonuses: i32,
}

impl TurnContext {
    fn new(game: &GameState) -> Self {
        let player = game.current_player();
        let mut col_counts = [0i32; 5];
        let mut color_counts = [0i32; 5];
        let mut full_rows = 0i32;
        for (r, row) in player.played_tiles.iter().enumerate() {
            let mut row_full = true;
            for (c, &played) in row.iter().enumerate() {
                if played {
                    col_counts[c] += 1;
                    color_counts[(c + 5 - r) % 5] += 1;
                } else {
                    row_full = false;
                }
            }
            if row_full {
                full_rows += 1;
            }
        }
        let full_cols = col_counts.iter().filter(|&&n| n == 5).count() as i32;
        let full_kinds =
            color_counts.iter().filter(|&&n| n == 5).count() as i32;
        let raw_bonuses = full_rows * crate::player_state::ROW_BONUS
            + full_cols * crate::player_state::COL_BONUS
            + full_kinds * crate::player_state::KIND_BONUS;
        let col_progress_sq = col_counts.map(|n| n * n);
        let color_progress_sq = color_counts.map(|n| n * n);

        let mut completed_grid = player.played_tiles;
        let mut completed_round_score = 0;
        let mut any_completed = false;
        for row in 0..5 {
            if player.working_count[row] > row {
                let col = played_column(row, player.working_color[row]);
                completed_grid[row][col] = true;
                completed_round_score +=
                    crate::player_state::score_tile(&completed_grid, row, col);
                any_completed = true;
            }
        }
        let completed_bonuses = if any_completed {
            crate::player_state::all_bonuses(&completed_grid)
        } else {
            raw_bonuses
        };

        Self {
            prev_score: player.score(),
            base_trashed: player.trashed_tiles.len(),
            start_token_available: game.is_start_token_available(),
            remaining_by_color: game.remaining_tiles_by_color(),
            col_progress_sq,
            color_progress_sq,
            completed_grid,
            completed_round_score,
            completed_bonuses,
        }
    }
}

impl GreedyAgent {
    pub fn new() -> Self {
        Self {
            first_player_bias: 5,
            new_row_bias: -50,
            new_row_bias_factor: -3,
            center_bias: 8,
            num_tiles_bias: 12,
            middle_bias: 4,
            column_progress_bias: 2,
            color_progress_bias: 3,
            row_complete_bias: 4,
            impossible_row_penalty: 15,
            potential_row_bias: 8,
        }
    }

    fn score_move(
        &self,
        game: &GameState,
        ctx: &TurnContext,
        m: &Move,
        num_tiles: usize,
    ) -> (i32, i32) {
        let mut bias: i32 = 0;
        let player = game.current_player();
        let mut num_trashed = ctx.base_trashed;

        if m.is_from_center() {
            bias += self.center_bias;
            if ctx.start_token_available {
                bias += self.first_player_bias;
                num_trashed += 1;
            }
        }
        if player.is_new_working_row(m.working_row) {
            bias += self.new_row_bias
                + m.working_row as i32 * self.new_row_bias_factor;
        }
        bias += self.num_tiles_bias * num_tiles as i32;

        if m.working_row == 5 {
            // Placing all tile(s) in the trash.
            num_trashed += num_tiles;
            // No need to simulate, we can score directly.
            let score = (ctx.prev_score
                + ctx.completed_round_score
                + total_penalty(num_trashed))
            .max(0)
                + ctx.completed_bonuses;
            return (score, bias);
        }

        let column = played_column(m.working_row, m.color);
        // L1 distance from the center tile (2,2)
        let l1_dist =
            (2 - column as i32).abs() + (2 - m.working_row as i32).abs();
        // Negate + offset the distance to favor tiles closer to the center.
        // Max L1 distance is 4 (in the corner tiles).
        bias += self.middle_bias * (4 - l1_dist);

        // Check how close this gets us to the next bonuses.
        bias += self.column_progress_bias * ctx.col_progress_sq[column];
        bias +=
            self.color_progress_bias * ctx.color_progress_sq[m.color as usize];

        let limit = m.working_row + 1;
        let prev_count = player.working_count[m.working_row];
        let new_count = (prev_count + num_tiles).min(limit);
        if prev_count + num_tiles > limit {
            num_trashed += prev_count + num_tiles - limit;
        }
        let remaining = limit - new_count;

        let score = if remaining == 0 {
            // Simulate updating the grid and scoring with this row completed.
            let mut grid = player.played_tiles;
            let mut round_score = 0;
            for row in 0..5 {
                let col = if row == m.working_row {
                    column
                } else if player.working_count[row] > row {
                    played_column(row, player.working_color[row])
                } else {
                    continue;
                };
                grid[row][col] = true;
                round_score += crate::player_state::score_tile(&grid, row, col);
            }
            round_score += total_penalty(num_trashed);
            // Row is complete, bigger rows are better.
            bias += self.row_complete_bias * (m.working_row as i32);
            (ctx.prev_score + round_score).max(0)
                + crate::player_state::all_bonuses(&grid)
        } else {
            if ctx.remaining_by_color[m.color as usize] < remaining + num_tiles
            {
                // Row is impossible to complete, apply a penalty to the bias.
                bias -= remaining as i32 * self.impossible_row_penalty;
            } else {
                // Row could be completed this round, so let's bias toward more
                // valuable rows.
                let potential_points = crate::player_state::score_tile(
                    &ctx.completed_grid,
                    m.working_row,
                    column,
                );
                bias += potential_points * self.potential_row_bias;
            }
            (ctx.prev_score
                + ctx.completed_round_score
                + total_penalty(num_trashed))
            .max(0)
                + ctx.completed_bonuses
        };

        (score, bias)
    }
}

impl Default for GreedyAgent {
    fn default() -> Self {
        Self::new()
    }
}

pub struct RoundPlanningAgent {
    num_branches: usize,
    max_depth: usize,
    greedy: GreedyAgent,
    value_model: Box<dyn ValueModel>,
}

impl Agent for RoundPlanningAgent {
    fn choose_action(&self, game: &GameState) -> Move {
        self.candidate_moves(game)
            .into_iter()
            .map(|m| {
                let val = self.evaluate_move(game, &m, self.max_depth);
                (m, val)
            })
            .max_by(|(_, va), (_, vb)| va.total_cmp(vb))
            .map(|(m, _)| m)
            .unwrap()
    }
}

impl RoundPlanningAgent {
    pub fn new(num_branches: usize, max_depth: usize) -> Self {
        Self::with_value_model(num_branches, max_depth, ScoreValueModel)
    }

    pub fn with_value_model(
        num_branches: usize,
        max_depth: usize,
        value_model: impl ValueModel + 'static,
    ) -> Self {
        Self {
            num_branches,
            max_depth,
            greedy: GreedyAgent::new(),
            value_model: Box::new(value_model),
        }
    }

    fn evaluate_move(&self, game: &GameState, m: &Move, depth: usize) -> f64 {
        let mut ng = game.clone();
        let my_idx = game.curr_player_idx;
        if ng.take_turn(m).unwrap() {
            ng.finish_round().unwrap();
            self.value_model.evaluate(&ng, my_idx)
        } else {
            self.rollout(my_idx, &mut ng, depth)
        }
    }
    fn candidate_moves(&self, game: &GameState) -> Vec<Move> {
        let ctx = TurnContext::new(game);
        let mut top: Vec<(Move, (i32, i32))> =
            Vec::with_capacity(self.num_branches);
        game.for_each_unique_valid_move_with_count(|m, num_tiles| {
            let score = self.greedy.score_move(game, &ctx, &m, num_tiles);
            if top.len() < self.num_branches {
                top.push((m, score));
            } else if let Some((min_idx, &(_, min_score))) =
                top.iter().enumerate().min_by_key(|(_, (_, s))| *s)
                && score >= min_score
            {
                top[min_idx] = (m, score);
            }
        });
        if top.is_empty() {
            panic!("No moves to choose from! GameState: {:?}", game);
        }
        top.into_iter().map(|(m, _)| m).collect()
    }
    fn rollout(&self, idx: usize, game: &mut GameState, depth: usize) -> f64 {
        loop {
            if depth > 0 && game.curr_player_idx == idx {
                return self
                    .candidate_moves(game)
                    .into_iter()
                    .map(|m| self.evaluate_move(game, &m, depth - 1))
                    .max_by(f64::total_cmp)
                    .unwrap();
            } else {
                let m = self.greedy.choose_action(game);
                if game.take_turn(&m).unwrap() {
                    game.finish_round().unwrap();
                    return self.value_model.evaluate(game, idx);
                }
            }
        }
    }
}

fn total_penalty(num_trashed: usize) -> i32 {
    // Prefix sums derived from `player_state::PENALTIES` ([-1, -1, -2, -2, -2, -3, -3]).
    const CUM_PENALTIES: [i32; 8] = [0, -1, -2, -4, -6, -8, -11, -14];
    CUM_PENALTIES[num_trashed.min(7)]
}

#[derive(Clone, Copy)]
enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
struct TTEntry {
    plies: usize,
    value: f64,
    bound: Bound,
}

/// Adversarial within-round search agent using a [`ValueModel`] at round end.
///
/// - In 2-player games, runs exact Negamax with Alpha-Beta pruning and a
///   within-round transposition table over `0.5 * (V(me) - V(opp))`.
/// - In 3+ player games, runs Max^n search where every player maximizes their
///   own `ValueModel` value.
/// - Supports a wider `root_branches` beam (with optional tactical start-token
///   and opponent-blocking candidates) and deeper `two_player_plies` for 2p.
/// - Beyond the ply horizon (when a round has not ended yet), finishes the
///   round via a fast `GreedyAgent` rollout.
pub struct AdversarialSearchAgent {
    num_branches: usize,
    root_branches: usize,
    max_plies: usize,
    two_player_plies: usize,
    tactical_moves: bool,
    direct_eval: bool,
    value_order_interior: bool,
    greedy: GreedyAgent,
    value_model: Box<dyn ValueModel>,
}

impl AdversarialSearchAgent {
    pub fn new(
        num_branches: usize,
        max_plies: usize,
        value_model: impl ValueModel + 'static,
    ) -> Self {
        Self {
            num_branches,
            root_branches: num_branches,
            max_plies,
            two_player_plies: max_plies,
            tactical_moves: false,
            direct_eval: false,
            value_order_interior: false,
            greedy: GreedyAgent::new(),
            value_model: Box::new(value_model),
        }
    }

    pub fn with_root_branches(mut self, root_branches: usize) -> Self {
        self.root_branches = root_branches;
        self
    }

    pub fn with_two_player_plies(mut self, two_player_plies: usize) -> Self {
        self.two_player_plies = two_player_plies;
        self
    }

    pub fn with_tactical_moves(mut self, tactical_moves: bool) -> Self {
        self.tactical_moves = tactical_moves;
        self
    }

    /// Evaluate mid-round leaves directly with `ValueModel` (no `GreedyAgent`
    /// rollouts) and rank root moves directly with 1-ply `ValueModel`.
    pub fn with_direct_eval(mut self, direct_eval: bool) -> Self {
        self.direct_eval = direct_eval;
        self
    }

    /// Also use direct 1-ply `ValueModel` ordering at interior nodes (making
    /// search 100% `GreedyAgent`-free when combined with `direct_eval`).
    pub fn with_value_order_interior(
        mut self,
        value_order_interior: bool,
    ) -> Self {
        self.value_order_interior = value_order_interior;
        self
    }

    fn opponent_urgent_colors(game: &GameState, my_idx: usize) -> u8 {
        let mut mask = 0u8;
        for (i, p) in game.players.iter().enumerate() {
            if i == my_idx {
                continue;
            }
            for r in 0..5 {
                let cnt = p.working_count[r];
                let col = p.working_color[r];
                if cnt > 0 && col.is_movable() {
                    let rem = (r + 1).saturating_sub(cnt);
                    if rem <= 2 {
                        mask |= 1u8 << (col as usize);
                    }
                }
            }
        }
        mask
    }

    fn ordered_candidate_moves(
        &self,
        game: &GameState,
        limit: usize,
        include_tactical: bool,
    ) -> Vec<Move> {
        let ctx = TurnContext::new(game);
        let mut top: Vec<(Move, (i32, i32))> = Vec::with_capacity(limit + 2);
        let want_center = include_tactical && game.is_start_token_available();
        let urgent_mask = if include_tactical {
            Self::opponent_urgent_colors(game, game.curr_player_idx)
        } else {
            0
        };
        let mut best_center: Option<(Move, (i32, i32))> = None;
        let mut best_block: Option<(Move, (i32, i32))> = None;

        game.for_each_unique_valid_move_with_count(|m, num_tiles| {
            let score = self.greedy.score_move(game, &ctx, &m, num_tiles);
            if top.len() < limit {
                top.push((m, score));
            } else if let Some((min_idx, &(_, min_score))) =
                top.iter().enumerate().min_by_key(|(_, (_, s))| *s)
                && score > min_score
            {
                top[min_idx] = (m, score);
            }
            if want_center
                && m.is_from_center()
                && best_center.is_none_or(|(_, s)| score > s)
            {
                best_center = Some((m, score));
            }
            if urgent_mask & (1u8 << (m.color as usize)) != 0
                && best_block.is_none_or(|(_, s)| score > s)
            {
                best_block = Some((m, score));
            }
        });
        if top.is_empty() {
            panic!("No moves to choose from! GameState: {:?}", game);
        }
        let already_in = |top: &[(Move, (i32, i32))], cand: Move| {
            top.iter().any(|(m, _)| {
                m.factory_idx == cand.factory_idx
                    && m.color == cand.color
                    && m.working_row == cand.working_row
            })
        };
        if let Some((cm, cs)) = best_center
            && !already_in(&top, cm)
        {
            top.push((cm, cs));
        }
        if let Some((bm, bs)) = best_block
            && !already_in(&top, bm)
        {
            top.push((bm, bs));
        }
        // Order descending so best moves are searched first for alpha-beta pruning.
        top.sort_by_key(|a| std::cmp::Reverse(a.1));
        top.into_iter().map(|(m, _)| m).collect()
    }

    /// Rank legal moves with 1-ply `ValueModel` evaluation and return the top
    /// `limit` descending. When `prefilter_limit` is `Some(k)`, first narrows
    /// candidates via cheap heuristic + tactical moves before `ValueModel`
    /// reranking; when `None`, scores every unique legal move directly.
    fn value_ordered_moves(
        &self,
        game: &GameState,
        limit: usize,
        prefilter_limit: Option<usize>,
    ) -> Vec<Move> {
        let curr = game.curr_player_idx;
        let is_2p = game.players.len() == 2;
        let mut scored: Vec<(Move, f64)> =
            Vec::with_capacity(prefilter_limit.unwrap_or(48));
        let mut score_one = |m: Move| {
            let mut ng = game.clone();
            if ng.take_turn(&m).unwrap() {
                ng.finish_round().unwrap();
            }
            let val = if is_2p {
                self.eval_two_player(&ng, curr)
            } else {
                self.value_model.evaluate(&ng, curr)
            };
            scored.push((m, val));
        };
        if let Some(k) = prefilter_limit {
            for m in self.ordered_candidate_moves(game, k, self.tactical_moves)
            {
                score_one(m);
            }
        } else {
            game.for_each_unique_valid_move_with_count(|m, _| score_one(m));
        }
        if scored.is_empty() {
            panic!("No moves to choose from! GameState: {:?}", game);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(limit);
        scored.into_iter().map(|(m, _)| m).collect()
    }

    fn interior_moves(&self, game: &GameState) -> Vec<Move> {
        if self.value_order_interior {
            let prefilter = (self.num_branches * 2 + 2).max(10);
            self.value_ordered_moves(game, self.num_branches, Some(prefilter))
        } else {
            self.ordered_candidate_moves(game, self.num_branches, false)
        }
    }

    fn finish_via_rollout(&self, game: &mut GameState) {
        loop {
            let m = self.greedy.choose_action(game);
            if game.take_turn(&m).unwrap() {
                game.finish_round().unwrap();
                return;
            }
        }
    }

    fn eval_two_player(&self, game: &GameState, perspective: usize) -> f64 {
        let vals = self.value_model.evaluate_all(game);
        0.5 * (vals[perspective] - vals[1 - perspective])
    }

    fn negamax(
        &self,
        game: &GameState,
        plies: usize,
        mut alpha: f64,
        mut beta: f64,
        tt: &mut HashMap<TwoPlayerRoundKey, TTEntry>,
    ) -> f64 {
        let curr = game.curr_player_idx;
        if plies == 0 {
            if self.direct_eval {
                return self.eval_two_player(game, curr);
            }
            let mut ng = game.clone();
            self.finish_via_rollout(&mut ng);
            return self.eval_two_player(&ng, curr);
        }
        let alpha_orig = alpha;
        let key = game.two_player_round_key();
        if let Some(&entry) = tt.get(&key)
            && entry.plies >= plies
        {
            match entry.bound {
                Bound::Exact => return entry.value,
                Bound::Lower => alpha = alpha.max(entry.value),
                Bound::Upper => beta = beta.min(entry.value),
            }
            if alpha >= beta {
                return entry.value;
            }
        }

        let moves = self.interior_moves(game);
        let mut best = f64::NEG_INFINITY;
        for m in moves {
            let mut ng = game.clone();
            let val = if ng.take_turn(&m).unwrap() {
                ng.finish_round().unwrap();
                self.eval_two_player(&ng, curr)
            } else {
                -self.negamax(&ng, plies - 1, -beta, -alpha, tt)
            };
            if val > best {
                best = val;
            }
            if val > alpha {
                alpha = val;
            }
            if alpha >= beta {
                break;
            }
        }

        let bound = if best <= alpha_orig {
            Bound::Upper
        } else if best >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        };
        tt.entry(key)
            .and_modify(|e| {
                if plies >= e.plies {
                    *e = TTEntry {
                        plies,
                        value: best,
                        bound,
                    };
                }
            })
            .or_insert(TTEntry {
                plies,
                value: best,
                bound,
            });
        best
    }

    fn maxn(&self, game: &GameState, plies: usize) -> [f64; 4] {
        let curr = game.curr_player_idx;
        if plies == 0 {
            if self.direct_eval {
                return self.value_model.evaluate_all(game);
            }
            let mut ng = game.clone();
            self.finish_via_rollout(&mut ng);
            return self.value_model.evaluate_all(&ng);
        }
        let moves = self.interior_moves(game);
        let mut best_vec: Option<[f64; 4]> = None;
        for m in moves {
            let mut ng = game.clone();
            let vals = if ng.take_turn(&m).unwrap() {
                ng.finish_round().unwrap();
                self.value_model.evaluate_all(&ng)
            } else {
                self.maxn(&ng, plies - 1)
            };
            if best_vec.as_ref().is_none_or(|b| vals[curr] > b[curr]) {
                best_vec = Some(vals);
            }
        }
        best_vec.unwrap()
    }
}

impl Agent for AdversarialSearchAgent {
    fn choose_action(&self, game: &GameState) -> Move {
        let curr = game.curr_player_idx;
        let moves = if self.direct_eval {
            self.value_ordered_moves(game, self.root_branches, None)
        } else {
            self.ordered_candidate_moves(
                game,
                self.root_branches,
                self.tactical_moves,
            )
        };
        if game.players.len() == 2 {
            let mut tt = HashMap::new();
            let mut best_move = moves[0];
            let mut alpha = f64::NEG_INFINITY;
            let plies = self.two_player_plies.saturating_sub(1);
            for m in moves {
                let mut ng = game.clone();
                let val = if ng.take_turn(&m).unwrap() {
                    ng.finish_round().unwrap();
                    self.eval_two_player(&ng, curr)
                } else {
                    -self.negamax(
                        &ng,
                        plies,
                        f64::NEG_INFINITY,
                        -alpha,
                        &mut tt,
                    )
                };
                if val > alpha {
                    alpha = val;
                    best_move = m;
                }
            }
            best_move
        } else {
            let mut best_move = moves[0];
            let mut best_val = f64::NEG_INFINITY;
            let plies = self.max_plies.saturating_sub(1);
            for m in moves {
                let mut ng = game.clone();
                let val = if ng.take_turn(&m).unwrap() {
                    ng.finish_round().unwrap();
                    self.value_model.evaluate(&ng, curr)
                } else {
                    let vals = self.maxn(&ng, plies);
                    vals[curr]
                };
                if val > best_val {
                    best_val = val;
                    best_move = m;
                }
            }
            best_move
        }
    }
}

#[test]
fn alpha_beta_matches_unpruned_minimax() {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::from_seed([99; 32]);
    let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
    gs.start_round();
    let agent = AdversarialSearchAgent::new(4, 4, LinearValueModel::default());

    let mut tt = HashMap::new();
    let ab_val =
        agent.negamax(&gs, 4, f64::NEG_INFINITY, f64::INFINITY, &mut tt);
    // Unpruned reference minimax (no pruning, no TT).
    fn unpruned(
        a: &AdversarialSearchAgent,
        g: &GameState,
        plies: usize,
    ) -> f64 {
        let curr = g.curr_player_idx;
        if plies == 0 {
            let mut ng = g.clone();
            a.finish_via_rollout(&mut ng);
            return a.eval_two_player(&ng, curr);
        }
        a.ordered_candidate_moves(g, a.num_branches, false)
            .into_iter()
            .map(|m| {
                let mut ng = g.clone();
                if ng.take_turn(&m).unwrap() {
                    ng.finish_round().unwrap();
                    a.eval_two_player(&ng, curr)
                } else {
                    -unpruned(a, &ng, plies - 1)
                }
            })
            .max_by(f64::total_cmp)
            .unwrap()
    }
    let ref_val = unpruned(&agent, &gs, 4);
    assert!((ab_val - ref_val).abs() < 1e-12, "{ab_val} vs {ref_val}");
}

#[test]
fn adversarial_search_plays_2p_and_4p_rounds() {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    for names in [&["A", "B"][..], &["A", "B", "C", "D"][..]] {
        let mut rng = ChaCha8Rng::from_seed([101; 32]);
        let mut gs = GameState::new(names, &mut rng).unwrap();
        let agent =
            AdversarialSearchAgent::new(4, 2, LinearValueModel::default());
        gs.start_round();
        loop {
            let m = agent.choose_action(&gs);
            if gs.take_turn(&m).unwrap() {
                break;
            }
        }
        gs.finish_round().unwrap();
    }
}

#[test]
fn alpha_beta_matches_unpruned_minimax_direct_eval() {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::from_seed([77; 32]);
    let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
    gs.start_round();

    for value_order in [false, true] {
        let agent =
            AdversarialSearchAgent::new(4, 3, LinearValueModel::default())
                .with_direct_eval(true)
                .with_value_order_interior(value_order);
        let mut tt = HashMap::new();
        let ab_val =
            agent.negamax(&gs, 3, f64::NEG_INFINITY, f64::INFINITY, &mut tt);

        fn unpruned(
            a: &AdversarialSearchAgent,
            g: &GameState,
            plies: usize,
        ) -> f64 {
            let curr = g.curr_player_idx;
            if plies == 0 {
                return a.eval_two_player(g, curr);
            }
            a.interior_moves(g)
                .into_iter()
                .map(|m| {
                    let mut ng = g.clone();
                    if ng.take_turn(&m).unwrap() {
                        ng.finish_round().unwrap();
                        a.eval_two_player(&ng, curr)
                    } else {
                        -unpruned(a, &ng, plies - 1)
                    }
                })
                .max_by(f64::total_cmp)
                .unwrap()
        }
        let ref_val = unpruned(&agent, &gs, 3);
        assert!(
            (ab_val - ref_val).abs() < 1e-12,
            "value_order={value_order}: {ab_val} vs {ref_val}"
        );
    }
}

#[test]
fn direct_eval_plays_2p_and_4p_rounds() {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    for value_order in [false, true] {
        for names in [&["A", "B"][..], &["A", "B", "C", "D"][..]] {
            let mut rng = ChaCha8Rng::from_seed([103; 32]);
            let mut gs = GameState::new(names, &mut rng).unwrap();
            let agent =
                AdversarialSearchAgent::new(4, 2, LinearValueModel::default())
                    .with_direct_eval(true)
                    .with_value_order_interior(value_order);
            gs.start_round();
            loop {
                let m = agent.choose_action(&gs);
                if gs.take_turn(&m).unwrap() {
                    break;
                }
            }
            gs.finish_round().unwrap();
        }
    }
}

#[test]
fn greedy_trash_move_preserves_completed_row_score() {
    use crate::colors::Color;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::from_seed([7; 32]);
    let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
    gs.start_round();
    // Give the current player two already-completed working rows (worth 3 pts).
    let p = &mut gs.players[gs.curr_player_idx];
    p.working_count[0] = 1;
    p.working_color[0] = Color::Blue; // (0, 0) -> 1 pt
    p.working_count[1] = 2;
    p.working_color[1] = Color::Purple; // (1, 0) -> 2 pts (adjacent to (0, 0))

    let agent = GreedyAgent::new();
    let ctx = TurnContext::new(&gs);
    let mv = gs.valid_moves()[0];
    let trash_mv = Move {
        factory_idx: mv.factory_idx,
        color: mv.color,
        working_row: 5,
    };
    let (trash_score, _) = agent.score_move(&gs, &ctx, &trash_mv, 1);
    // Expected: 3 completed-row points minus 1 trash penalty = 2.
    assert_eq!(trash_score, 2);
}
