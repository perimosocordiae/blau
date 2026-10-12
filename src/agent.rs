use crate::game_state::GameState;
use crate::player_move::Move;
use crate::player_state::{PlayerState, played_column};
use rand::seq::IndexedRandom;

pub fn create_agent(difficulty: usize) -> Box<dyn Agent + Send> {
    match difficulty {
        0 => Box::<GreedyAgent>::default(),
        1 => Box::new(RoundPlanningAgent::new(6, false)),
        _ => Box::new(RoundPlanningAgent::new(6, true)),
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
        *game
            .valid_moves()
            .iter()
            .max_by_key(|m| self.score_move(game, m))
            .unwrap_or_else(|| {
                panic!("No moves to choose from! GameState: {:?}", game)
            })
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

    fn score_move(&self, game: &GameState, m: &Move) -> (i32, i32) {
        let mut bias: i32 = 0;
        let player = game.current_player();
        let mut num_trashed = player.trashed_tiles.len();

        if m.is_from_center() {
            bias += self.center_bias;
            if game.is_start_token_available() {
                bias += self.first_player_bias;
                num_trashed += 1;
            }
        }
        if player.is_new_working_row(m.working_row) {
            bias += self.new_row_bias
                + m.working_row as i32 * self.new_row_bias_factor;
        }
        let num_tiles = game.num_tiles_taken(m).expect("Cannot score move");
        bias += self.num_tiles_bias * num_tiles as i32;

        if m.working_row == 5 {
            // Placing all tile(s) in the trash.
            num_trashed += num_tiles;
            // No need to simulate, we can score directly.
            let score = (player.score() + total_penalty(num_trashed)).max(0)
                + crate::player_state::col_bonus(&player.played_tiles)
                + crate::player_state::row_bonus(&player.played_tiles)
                + crate::player_state::kind_bonus(&player.played_tiles);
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
        let column_progress =
            player.played_tiles.iter().filter(|row| row[column]).count();
        bias += self.column_progress_bias
            * (column_progress * column_progress) as i32;
        let color_progress = player
            .played_tiles
            .iter()
            .enumerate()
            .filter(|(r, row)| row[played_column(*r, m.color)])
            .count();
        bias +=
            self.color_progress_bias * (color_progress * color_progress) as i32;

        let limit = m.working_row + 1;
        let prev_count = player.working_count[m.working_row];
        let new_count = (prev_count + num_tiles).min(limit);

        // Simulate adding the tiles to the working row.
        let mut grid = player.played_tiles;
        let mut working_count = player.working_count;
        let mut working_color = player.working_color;
        working_color[m.working_row] = m.color;
        if prev_count + num_tiles > limit {
            num_trashed += prev_count + num_tiles - limit;
        }
        working_count[m.working_row] = new_count;

        // Simulate updating the grid and scoring.
        let mut round_score = 0;
        for row in 0..5 {
            if working_count[row] > row {
                let col = played_column(row, working_color[row]);
                grid[row][col] = true;
                round_score += crate::player_state::score_tile(&grid, row, col);
            }
        }
        round_score += total_penalty(num_trashed);
        let prev_score = player.score();
        let score = (prev_score + round_score).max(0)
            + crate::player_state::col_bonus(&grid)
            + crate::player_state::row_bonus(&grid)
            + crate::player_state::kind_bonus(&grid);

        // Bias for the working row based on its completion status.
        let remaining = limit - new_count;
        if remaining == 0 {
            // Row is complete, bigger rows are better.
            bias += self.row_complete_bias * (m.working_row as i32);
        } else if game.remaining_tiles_this_round(m.color)
            < remaining + num_tiles
        {
            // Row is impossible to complete, apply a penalty to the bias.
            bias -= remaining as i32 * self.impossible_row_penalty;
        } else {
            // Row could be completed this round, so let's bias toward more
            // valuable rows.
            let col = played_column(m.working_row, m.color);
            grid[m.working_row][col] = true;
            let potential_points =
                crate::player_state::score_tile(&grid, m.working_row, col);
            bias += potential_points * self.potential_row_bias;
        }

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
    recurse: bool,
    greedy: GreedyAgent,
}

impl Agent for RoundPlanningAgent {
    fn choose_action(&self, game: &GameState) -> Move {
        let depth = if self.recurse { 1 } else { 0 };
        self.candidate_moves(game)
            .into_iter()
            .max_by_key(|m| self.evaluate_move(game, m, depth))
            .unwrap()
    }
}

impl RoundPlanningAgent {
    pub fn new(num_branches: usize, recurse: bool) -> Self {
        Self {
            num_branches,
            recurse,
            greedy: GreedyAgent::new(),
        }
    }
    fn evaluate_move(&self, game: &GameState, m: &Move, depth: usize) -> i32 {
        let mut ng = game.clone();
        let my_idx = game.curr_player_idx;
        if ng.take_turn(m).unwrap() {
            player_score(&mut ng.players[my_idx])
        } else {
            self.rollout(my_idx, &mut ng, depth)
        }
    }
    fn candidate_moves(&self, game: &GameState) -> Vec<Move> {
        let mut moves = game.valid_moves();
        if moves.is_empty() {
            panic!("No moves to choose from! GameState: {:?}", game);
        }
        moves.sort_by_cached_key(|m| self.greedy.score_move(game, m));
        let start = moves.len().saturating_sub(self.num_branches);
        moves.drain(0..start);
        moves
    }
    fn rollout(&self, idx: usize, game: &mut GameState, depth: usize) -> i32 {
        loop {
            if self.recurse && depth > 0 && game.curr_player_idx == idx {
                return self
                    .candidate_moves(game)
                    .into_iter()
                    .map(|m| self.evaluate_move(game, &m, depth - 1))
                    .max()
                    .unwrap();
            } else {
                let m = self.greedy.choose_action(game);
                if game.take_turn(&m).unwrap() {
                    return player_score(&mut game.players[idx]);
                }
            }
        }
    }
}

// TODO: Replace this with a more sophisticated scoring function, similar to
// the score + bias from the GreedyAgent, but consolidated into millipoints.
fn player_score(p: &mut PlayerState) -> i32 {
    p.score_round().expect("Cannot score round");
    p.score_bonuses();
    p.score()
}

fn total_penalty(num_trashed: usize) -> i32 {
    crate::player_state::PENALTIES
        .iter()
        .take(num_trashed)
        .sum::<i32>()
}
