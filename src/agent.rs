mod greedy;
pub mod mcts;
pub mod triaxial_net;

use crate::game_state::GameState;
use crate::player_move::Move;
use blau_api::AiLevel;
use rand::seq::IndexedRandom;
use triaxial_net::default_triaxial_net;

pub use greedy::GreedyAgent;
pub use mcts::MctsAgent;
pub use triaxial_net::TriAxialNet;

/// Number of distinct AI difficulty tiers exposed via [`create_agent`].
pub const NUM_AGENT_TIERS: usize = 7;

pub fn create_agent(level: AiLevel) -> Box<dyn Agent + Send + Sync> {
    create_agent_by_index(level.to_index(NUM_AGENT_TIERS))
}

/// Constructs an AI agent for a concrete 0-based tier (`0..NUM_AGENT_TIERS`),
/// starting from the classic `GreedyAgent` at tier 0 and scaling strictly
/// monotonically across pure-raw Tri-Axial AlphaZero MCTS tiers in both 2p and 4p:
///
/// - 0 (2p: 1500, 4p: 1500,  0.01ms/mv): fast hand-tuned positional greedy heuristic
/// - 1 (2p: 1668, 4p: 1616,  0.18ms/mv): pure-raw Tri-Axial policy (1 sim / zero search)
/// - 2 (2p: 1751, 4p: 1635,  0.53ms/mv): pure-raw Tri-Axial MCTS (4 sims)
/// - 3 (2p: 1816, 4p: 1636,  1.22ms/mv): pure-raw Tri-Axial MCTS (12 sims)
/// - 4 (2p: 1892, 4p: 1659,  2.99ms/mv): pure-raw Tri-Axial MCTS (32 sims)
/// - 5 (2p: 1995, 4p: 1686,  7.05ms/mv): pure-raw Tri-Axial MCTS (80 sims)
/// - 6 (2p: 2061, 4p: 1717, 26.40ms/mv): pure-raw Tri-Axial MCTS (256 sims)
pub fn create_agent_by_index(
    difficulty: usize,
) -> Box<dyn Agent + Send + Sync> {
    match difficulty {
        0 => Box::<GreedyAgent>::default(),
        1 => Box::new(MctsAgent::new(default_triaxial_net(), 1)),
        2 => Box::new(MctsAgent::new(default_triaxial_net(), 4)),
        3 => Box::new(MctsAgent::new(default_triaxial_net(), 12)),
        4 => Box::new(MctsAgent::new(default_triaxial_net(), 32)),
        5 => Box::new(MctsAgent::new(default_triaxial_net(), 80)),
        _ => Box::new(MctsAgent::new(default_triaxial_net(), 256)),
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

#[test]
fn all_seven_tiers_construct_and_choose_valid_moves() {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::from_seed([55; 32]);
    let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
    gs.start_round();
    let max_lvl = (NUM_AGENT_TIERS - 1) as u8;
    for lvl in 0..=max_lvl {
        let agent = create_agent(AiLevel::new(lvl, max_lvl));
        let mv = agent.choose_action(&gs);
        let mut ng = gs.clone();
        assert!(
            ng.take_turn(&mv).is_ok(),
            "tier {lvl} produced invalid move"
        );
    }
}
