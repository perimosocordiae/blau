use crate::game_state::GameState;
use crate::player_state::{PlayerState, all_bonuses};
use serde::{Deserialize, Serialize};

/// Evaluates a `GameState` (typically at the end of a round, after
/// `GameState::finish_round`) from the perspective of player `my_idx`.
pub trait ValueModel: Send + Sync {
    fn evaluate(&self, game: &GameState, my_idx: usize) -> f64;
}

impl ValueModel for Box<dyn ValueModel> {
    fn evaluate(&self, game: &GameState, my_idx: usize) -> f64 {
        (**self).evaluate(game, my_idx)
    }
}

/// Baseline value model: player's score plus projected end-of-game bonuses.
///
/// Matches the original `RoundPlanningAgent` evaluation heuristic.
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
    /// `my_idx`'s score plus projected end-of-game bonuses.
    ProjectedScore = 0,
    /// `ProjectedScore` minus best opponent's projected score.
    ScoreMargin,
    /// 1.0 if `my_idx` goes first next round, else 0.0.
    IsStartPlayer,
    /// Sum of squared tile counts across incomplete columns.
    ColProgress,
    /// Sum of squared tile counts across incomplete colors.
    ColorProgress,
    /// Sum of squared tile counts across incomplete rows.
    RowProgress,
    /// Sum of `(4 - L1 distance to center)` for played tiles.
    CenterOccupancy,
    /// Sum of `working_count / row_capacity` across unfinished rows.
    WorkingFillRatio,
    /// Number of empty working rows (flexibility next round).
    OpenWorkingRows,
    /// Current round number.
    RoundNumber,
    /// Number of players in the game (2, 3, or 4).
    NumPlayers,
}

/// Number of features produced by [`extract_features`].
pub const NUM_FEATURES: usize = Feature::NumPlayers as usize + 1;

/// Human-readable names corresponding to each [`Feature`] index.
pub const FEATURE_NAMES: [&str; NUM_FEATURES] = [
    "projected_score",
    "score_margin",
    "is_start_player",
    "col_progress",
    "color_progress",
    "row_progress",
    "center_occupancy",
    "working_fill_ratio",
    "open_working_rows",
    "round_number",
    "num_players",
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

/// Extracts a fixed-size feature vector describing a post-round `GameState`
/// from the perspective of player `my_idx`.
pub fn extract_features(
    game: &GameState,
    my_idx: usize,
) -> [f64; NUM_FEATURES] {
    let me = &game.players[my_idx];
    let my_proj = projected_score(game, me);

    let best_opp_proj = game
        .players
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != my_idx)
        .map(|(_, p)| projected_score(game, p))
        .max()
        .unwrap_or(my_proj);
    let score_margin = (my_proj - best_opp_proj) as f64;

    let is_start_player =
        if !game.is_finished() && game.start_player_idx() == my_idx {
            1.0
        } else {
            0.0
        };

    let mut row_counts = [0i32; 5];
    let mut col_counts = [0i32; 5];
    let mut color_counts = [0i32; 5];
    let mut center_occupancy = 0i32;
    for (r, row) in me.played_tiles.iter().enumerate() {
        for (c, &played) in row.iter().enumerate() {
            if played {
                row_counts[r] += 1;
                col_counts[c] += 1;
                color_counts[(c + 5 - r) % 5] += 1;
                let l1 = (2 - r as i32).abs() + (2 - c as i32).abs();
                center_occupancy += 4 - l1;
            }
        }
    }
    let sq_incomplete = |counts: [i32; 5]| -> f64 {
        counts
            .into_iter()
            .filter(|&n| n < 5)
            .map(|n| (n * n) as f64)
            .sum()
    };

    let mut working_fill_ratio = 0.0;
    let mut open_working_rows = 0.0;
    for (r, &count) in me.working_count.iter().enumerate() {
        if count == 0 {
            open_working_rows += 1.0;
        } else {
            working_fill_ratio += count as f64 / (r + 1) as f64;
        }
    }

    let mut features = [0.0; NUM_FEATURES];
    features[Feature::ProjectedScore as usize] = my_proj as f64;
    features[Feature::ScoreMargin as usize] = score_margin;
    features[Feature::IsStartPlayer as usize] = is_start_player;
    features[Feature::ColProgress as usize] = sq_incomplete(col_counts);
    features[Feature::ColorProgress as usize] = sq_incomplete(color_counts);
    features[Feature::RowProgress as usize] = sq_incomplete(row_counts);
    features[Feature::CenterOccupancy as usize] = center_occupancy as f64;
    features[Feature::WorkingFillRatio as usize] = working_fill_ratio;
    features[Feature::OpenWorkingRows as usize] = open_working_rows;
    features[Feature::RoundNumber as usize] = game.round_number() as f64;
    features[Feature::NumPlayers as usize] = game.players.len() as f64;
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
    pub weights: [f64; NUM_FEATURES],
    pub bias: f64,
}

impl LinearValueModel {
    pub fn new(weights: [f64; NUM_FEATURES], bias: f64) -> Self {
        Self { weights, bias }
    }
}

impl Default for LinearValueModel {
    fn default() -> Self {
        // Starter hand-tuned weights for iterating via self-play:
        // prioritizes projected score + margin over opponents, with small
        // bonuses for start-player priority and board progress.
        let mut weights = [0.0; NUM_FEATURES];
        weights[Feature::ProjectedScore as usize] = 1.0;
        weights[Feature::ScoreMargin as usize] = 0.5;
        weights[Feature::IsStartPlayer as usize] = 1.5;
        weights[Feature::ColProgress as usize] = 0.15;
        weights[Feature::ColorProgress as usize] = 0.2;
        weights[Feature::RowProgress as usize] = 0.05;
        weights[Feature::CenterOccupancy as usize] = 0.15;
        weights[Feature::WorkingFillRatio as usize] = 0.5;
        weights[Feature::OpenWorkingRows as usize] = 0.25;
        Self { weights, bias: 0.0 }
    }
}

impl ValueModel for LinearValueModel {
    fn evaluate(&self, game: &GameState, my_idx: usize) -> f64 {
        if game.is_finished() {
            return terminal_margin(game, my_idx);
        }
        let features = extract_features(game, my_idx);
        let dot: f64 =
            self.weights.iter().zip(&features).map(|(w, x)| w * x).sum();
        self.bias + dot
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

    fn forward(&self, input: &[f64], relu: bool) -> Vec<f64> {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(self.weights.len(), self.out_dim() * self.in_dim);
        self.weights
            .chunks_exact(self.in_dim)
            .zip(&self.biases)
            .map(|(row, &bias)| {
                let sum: f64 = bias
                    + row.iter().zip(input).map(|(w, x)| w * x).sum::<f64>();
                if relu { sum.max(0.0) } else { sum }
            })
            .collect()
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
        let mut expected_in = NUM_FEATURES;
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

impl ValueModel for MlpValueModel {
    fn evaluate(&self, game: &GameState, my_idx: usize) -> f64 {
        if game.is_finished() {
            return terminal_margin(game, my_idx);
        }
        let mut activations = extract_features(game, my_idx).to_vec();
        let last = self.layers.len() - 1;
        for (idx, layer) in self.layers.iter().enumerate() {
            activations = layer.forward(&activations, idx < last);
        }
        activations[0]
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
            ValueModelSpec::Linear(model) => Ok(Box::new(model)),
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
}
