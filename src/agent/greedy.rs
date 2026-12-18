use super::Agent;
use crate::game_state::GameState;
use crate::player_move::Move;
use crate::player_state::played_column;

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
/// completed-row bonus simulations inside the hot loop.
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
        let mut completed_grid = player.played_tiles;
        let mut completed_round_score = 0;
        for row in 0..5 {
            if player.working_count[row] > row {
                let col = played_column(row, player.working_color[row]);
                completed_grid[row][col] = true;
                completed_round_score +=
                    crate::player_state::score_tile(&completed_grid, row, col);
            }
        }

        let mut col_counts = [0i32; 5];
        let mut color_counts = [0i32; 5];
        let mut full_rows = 0i32;
        for (r, row) in completed_grid.iter().enumerate() {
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
        let completed_bonuses = full_rows * crate::player_state::ROW_BONUS
            + full_cols * crate::player_state::COL_BONUS
            + full_kinds * crate::player_state::KIND_BONUS;
        let col_progress_sq = col_counts.map(|n| n * n);
        let color_progress_sq = color_counts.map(|n| n * n);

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

fn total_penalty(num_trashed: usize) -> i32 {
    // Prefix sums derived from `player_state::PENALTIES` ([-1, -1, -2, -2, -2, -3, -3]).
    const CUM_PENALTIES: [i32; 8] = [0, -1, -2, -4, -6, -8, -11, -14];
    CUM_PENALTIES[num_trashed.min(7)]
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

#[test]
fn greedy_bonus_progress_counts_completed_working_rows() {
    use crate::colors::Color;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::from_seed([19; 32]);
    let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
    gs.start_round();

    let ctx_before = TurnContext::new(&gs);
    assert_eq!(ctx_before.col_progress_sq[0], 0);
    assert_eq!(ctx_before.color_progress_sq[Color::Blue as usize], 0);

    // Complete row 0 with Blue -> lands at (row=0, col=0) at end of round.
    let p = &mut gs.players[gs.curr_player_idx];
    p.working_count[0] = 1;
    p.working_color[0] = Color::Blue;

    let ctx_after = TurnContext::new(&gs);
    assert_eq!(ctx_after.col_progress_sq[0], 1);
    assert_eq!(ctx_after.color_progress_sq[Color::Blue as usize], 1);

    // Scoring a move into row 1 Purple (lands at col 0) should gain column_progress_bias,
    // and a move into row 1 Blue (lands at col 1) should gain color_progress_bias.
    let agent = GreedyAgent::new();
    let mv_col0 = Move {
        factory_idx: 1,
        color: Color::Purple,
        working_row: 1,
    };
    let (_, bias_before_col) = agent.score_move(&gs, &ctx_before, &mv_col0, 1);
    let (_, bias_after_col) = agent.score_move(&gs, &ctx_after, &mv_col0, 1);
    assert!(bias_after_col > bias_before_col);

    let mv_blue = Move {
        factory_idx: 1,
        color: Color::Blue,
        working_row: 1,
    };
    let (_, bias_before_clr) = agent.score_move(&gs, &ctx_before, &mv_blue, 1);
    let (_, bias_after_clr) = agent.score_move(&gs, &ctx_after, &mv_blue, 1);
    assert!(bias_after_clr > bias_before_clr);
}

#[test]
fn greedy_score_move_matches_simulated_player_state() {
    use crate::colors::Color;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::from_seed([23; 32]);
    let mut gs = GameState::new(&["A", "B", "C"], &mut rng).unwrap();
    gs.start_round();

    // Play a few turns so center has tiles and players have partial/completed rows + trash.
    let agent = GreedyAgent::new();
    for _ in 0..5 {
        let mv = agent.choose_action(&gs);
        if gs.take_turn(&mv).unwrap() {
            break;
        }
    }
    // Also set an already-completed row 0 and partial row 2 on current player.
    let curr = gs.curr_player_idx;
    if gs.players[curr].working_count[0] == 0
        && !gs.players[curr].played_tiles[0][0]
    {
        gs.players[curr].working_count[0] = 1;
        gs.players[curr].working_color[0] = Color::Blue;
    }

    let ctx = TurnContext::new(&gs);
    let mut checked = 0usize;
    gs.for_each_valid_move_with_count(|m, num_tiles| {
        let (fast_score, _) = agent.score_move(&gs, &ctx, &m, num_tiles);

        // Simulate the exact move on a cloned PlayerState and score the round + bonuses.
        let mut sim = gs.current_player().clone();
        if m.is_from_center() && gs.is_start_token_available() {
            sim.send_to_trash(Color::Start, 1);
        }
        sim.add_tiles(m.working_row, m.color, num_tiles).unwrap();
        sim.score_round().unwrap();
        let sim_score =
            sim.score() + crate::player_state::all_bonuses(&sim.played_tiles);

        assert_eq!(
            fast_score, sim_score,
            "score_move mismatch on {m:?} (num_tiles={num_tiles})"
        );
        checked += 1;
    });
    assert!(checked > 10, "expected plenty of legal moves to check");
}
