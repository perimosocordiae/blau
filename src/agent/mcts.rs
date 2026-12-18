//! Multi-player Gumbel MCTS (PUCT + Sequential Halving) backed by
//! [`TriAxialNet`].
//!
//! - Uses a single neural forward pass per expanded node to obtain both the
//!   300-action policy prior and the `N`-player value vector.
//! - During self-play (`search_gumbel`), uses Gumbel Sequential Halving to
//!   guarantee policy improvement with as few as 16–48 simulations and returns
//!   the exact improved policy target `pi_improved` for training.
//! - During evaluation (`Agent::choose_action`), runs deterministic PUCT for
//!   `num_sims` simulations and picks the highest-visit move.

use super::Agent;
use super::triaxial_net::{
    PolicyMode, PolicyValueOutput, TriAxialNet, TriAxialScratch,
    extract_raw_state,
};
use crate::game_state::{ACTION_SPACE, GameState};
use crate::player_move::Move;
use rand::RngExt;
use std::sync::Arc;

/// Per-player leaf evaluation statistics in **absolute** player indices `0..n`.
///
/// Separates margin-shaped MCTS utility (`value`) from pure win probabilities
/// (`win_prob`) so search tie-breaking never leaks into win-probability targets.
#[derive(Clone, Copy)]
struct LeafStats {
    /// Margin-shaped MCTS utility: `win_prob + 0.05 * tanh(margin / 20)`.
    value: [f32; 4],
    /// Pure win probability distribution over active players `0..n` (sums to 1.0).
    win_prob: [f32; 4],
    /// Predicted (or exact terminal) score margin for each active player `0..n`.
    margin: [f32; 4],
}

struct Edge {
    action_id: u16,
    mv: Move,
    logit: f32,
    prior: f32,
    visits: u32,
    value_sum: [f32; 4],
    win_prob_sum: [f32; 4],
    margin_sum: [f32; 4],
    child: Option<usize>,
    terminal_value: Option<LeafStats>,
}

struct Node {
    curr_player: usize,
    edges: Vec<Edge>,
    total_visits: u32,
    /// Initial evaluation statistics for all `num_players` in **absolute** player indices.
    init: LeafStats,
}

/// Result of a Gumbel MCTS root search for self-play training.
pub struct GumbelSearchResult {
    pub chosen_move: Move,
    /// Improved policy target over `ACTION_SPACE` (sums to 1.0 over legal moves).
    pub improved_policy: [f32; ACTION_SPACE],
    /// Legal move mask (`1.0` for deduplicated canonical legal actions).
    pub legal_mask: [f32; ACTION_SPACE],
    /// Search-backed root win probability distribution (rotated perspective:
    /// slot `0` = `curr_player_idx`, sums to `1.0` over `0..n`).
    pub root_win_probs: [f32; 4],
    /// Search-backed root margin estimates (rotated perspective).
    pub root_margins: [f32; 4],
}

/// Multi-player AlphaZero / Gumbel MCTS agent using [`TriAxialNet`].
pub struct MctsAgent {
    net: Arc<TriAxialNet>,
    num_sims: usize,
    c_puct: f32,
    gumbel_max_actions: usize,
    gumbel_c_visit: f32,
    gumbel_c_scale: f32,
}

impl MctsAgent {
    pub fn new(net: Arc<TriAxialNet>, num_sims: usize) -> Self {
        Self {
            net,
            num_sims: num_sims.max(1),
            c_puct: 1.25,
            gumbel_max_actions: 12,
            gumbel_c_visit: 50.0,
            gumbel_c_scale: 0.1,
        }
    }

    pub fn with_c_puct(mut self, c_puct: f32) -> Self {
        self.c_puct = c_puct;
        self
    }

    pub fn with_gumbel_max_actions(mut self, m: usize) -> Self {
        self.gumbel_max_actions = m.max(2);
        self
    }

    /// Maps rotated network values, pure win probs, & margins (`slot 0 = curr_player_idx`)
    /// back to absolute player indices `0..n`.
    fn rotated_to_abs(
        out: &PolicyValueOutput,
        curr_player: usize,
        n: usize,
    ) -> LeafStats {
        let mut value = [0.0f32; 4];
        let mut win_prob = [0.0f32; 4];
        let mut margin = [0.0f32; 4];
        for slot in 0..n {
            let p = (curr_player + slot) % n;
            value[p] = out.mcts_value(slot);
            win_prob[p] = out.win_probs[slot];
            margin[p] = out.margins[slot];
        }
        LeafStats {
            value,
            win_prob,
            margin,
        }
    }

    /// Exact terminal utility, pure win shares, & margin vectors (absolute player indices `0..n`).
    fn exact_terminal_value(game: &GameState) -> LeafStats {
        let n = game.players.len();
        let best_key = game
            .players
            .iter()
            .map(|p| (p.score(), p.num_full_rows()))
            .max()
            .unwrap();
        let winners = game
            .players
            .iter()
            .filter(|p| (p.score(), p.num_full_rows()) == best_key)
            .count() as f32;
        let win_share = 1.0 / winners.max(1.0);
        let mut value = [0.0f32; 4];
        let mut win_prob = [0.0f32; 4];
        let mut margin = [0.0f32; 4];
        for p in 0..n {
            let is_win =
                (game.players[p].score(), game.players[p].num_full_rows())
                    == best_key;
            let wp = if is_win { win_share } else { 0.0 };
            let mg = game.terminal_margin(p) as f32;
            value[p] = wp + 0.05 * (mg / 20.0).tanh();
            win_prob[p] = wp;
            margin[p] = mg;
        }
        LeafStats {
            value,
            win_prob,
            margin,
        }
    }

    fn expand_node(
        &self,
        game: &GameState,
        scratch: &mut TriAxialScratch,
    ) -> Node {
        let n = game.players.len();
        let curr = game.curr_player_idx;
        let legal = game.canonical_legal_actions();
        debug_assert!(!legal.is_empty());
        let out = self.net.evaluate_game_with_policy_mode(
            game,
            scratch,
            PolicyMode::LegalOnly(&legal),
        );
        let init = Self::rotated_to_abs(&out, curr, n);

        let max_logit = legal
            .iter()
            .map(|&(aid, _)| out.policy_logits[aid])
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f32;
        let mut edges = Vec::with_capacity(legal.len());
        for &(aid, mv) in &legal {
            let l = out.policy_logits[aid];
            let p = (l - max_logit).exp();
            sum_exp += p;
            edges.push(Edge {
                action_id: aid as u16,
                mv,
                logit: l,
                prior: p,
                visits: 0,
                value_sum: [0.0; 4],
                win_prob_sum: [0.0; 4],
                margin_sum: [0.0; 4],
                child: None,
                terminal_value: None,
            });
        }
        let inv_sum = 1.0 / sum_exp.max(1e-12);
        for e in &mut edges {
            e.prior *= inv_sum;
        }
        Node {
            curr_player: curr,
            edges,
            total_visits: 0,
            init,
        }
    }

    /// Runs a single simulation starting from `root_edge_idx` (or PUCT at root
    /// when `forced_root_edge` is `None`).
    fn run_simulation(
        &self,
        root_game: &GameState,
        arena: &mut Vec<Node>,
        scratch: &mut TriAxialScratch,
        path: &mut Vec<(usize, usize)>,
        forced_root_edge: Option<usize>,
    ) {
        path.clear();
        let mut node_idx = 0usize;
        let mut sim_game = root_game.clone();
        let n = root_game.players.len();

        let leaf = loop {
            let edge_idx = if node_idx == 0
                && let Some(fe) = forced_root_edge
            {
                fe
            } else {
                let node = &arena[node_idx];
                let curr = node.curr_player;
                let sqrt_n = (node.total_visits.max(1) as f32).sqrt();
                let mut best_i = 0usize;
                let mut best_score = f32::NEG_INFINITY;
                for (i, e) in node.edges.iter().enumerate() {
                    let q = if e.visits > 0 {
                        e.value_sum[curr] / e.visits as f32
                    } else {
                        node.init.value[curr]
                    };
                    let u = self.c_puct * e.prior * sqrt_n
                        / (1.0 + e.visits as f32);
                    let score = q + u;
                    if score > best_score {
                        best_score = score;
                        best_i = i;
                    }
                }
                best_i
            };

            path.push((node_idx, edge_idx));
            let (mv, child_opt, term_opt) = {
                let e = &arena[node_idx].edges[edge_idx];
                (e.mv, e.child, e.terminal_value)
            };

            if let Some(tv) = term_opt {
                break tv;
            }
            if let Some(ch) = child_opt {
                let _ = sim_game.take_turn(&mv).unwrap();
                node_idx = ch;
                continue;
            }

            // Expand this unexpanded edge.
            let round_over = sim_game.take_turn(&mv).unwrap();
            if round_over {
                let game_over = sim_game.finish_round().unwrap();
                let v = if game_over {
                    Self::exact_terminal_value(&sim_game)
                } else {
                    let start = sim_game.start_player_idx();
                    let raw = extract_raw_state(&sim_game, start);
                    let out = self.net.evaluate_raw_with_policy_mode(
                        &raw,
                        scratch,
                        PolicyMode::None,
                    );
                    Self::rotated_to_abs(&out, start, n)
                };
                arena[node_idx].edges[edge_idx].terminal_value = Some(v);
                break v;
            } else {
                let child_node = self.expand_node(&sim_game, scratch);
                let v = child_node.init;
                let child_idx = arena.len();
                arena.push(child_node);
                arena[node_idx].edges[edge_idx].child = Some(child_idx);
                break v;
            }
        };

        // Backpropagate leaf utility, pure win probabilities, and margins along path.
        for &(ni, ei) in path.iter() {
            let node = &mut arena[ni];
            node.total_visits += 1;
            let edge = &mut node.edges[ei];
            edge.visits += 1;
            for p in 0..n {
                edge.value_sum[p] += leaf.value[p];
                edge.win_prob_sum[p] += leaf.win_prob[p];
                edge.margin_sum[p] += leaf.margin[p];
            }
        }
    }

    #[inline]
    fn sigma(&self, q: f32, max_visits: u32) -> f32 {
        (self.gumbel_c_visit + max_visits as f32) * self.gumbel_c_scale * q
    }

    /// Runs Gumbel Sequential Halving MCTS at the root and returns the chosen
    /// move + exact improved policy target `pi_improved` for self-play training.
    pub fn search_gumbel(
        &self,
        game: &GameState,
        rng: &mut impl rand::Rng,
    ) -> GumbelSearchResult {
        let mut scratch = self.net.new_scratch();
        let root = self.expand_node(game, &mut scratch);
        let num_edges = root.edges.len();
        let curr = root.curr_player;
        let n = game.players.len();

        let mut legal_mask = [0.0f32; ACTION_SPACE];
        for e in &root.edges {
            legal_mask[e.action_id as usize] = 1.0;
        }

        if num_edges == 1 {
            let mut improved_policy = [0.0f32; ACTION_SPACE];
            improved_policy[root.edges[0].action_id as usize] = 1.0;
            let mut root_win_probs = [0.0f32; 4];
            let mut root_margins = [0.0f32; 4];
            let mut sum_wp = 0.0f32;
            for slot in 0..n {
                let p = (curr + slot) % n;
                let wp = root.init.win_prob[p].max(0.0);
                root_win_probs[slot] = wp;
                root_margins[slot] = root.init.margin[p];
                sum_wp += wp;
            }
            if sum_wp > 1e-6 {
                for dst in root_win_probs.iter_mut().take(n) {
                    *dst /= sum_wp;
                }
            } else {
                for dst in root_win_probs.iter_mut().take(n) {
                    *dst = 1.0 / n as f32;
                }
            }
            return GumbelSearchResult {
                chosen_move: root.edges[0].mv,
                improved_policy,
                legal_mask,
                root_win_probs,
                root_margins,
            };
        }

        let mut arena = Vec::with_capacity(self.num_sims + 2);
        arena.push(root);
        let mut path: Vec<(usize, usize)> = Vec::with_capacity(24);

        // Sample annealed Gumbel noise for each legal root action (stronger
        // exploration in rounds 1-2, tighter play in later rounds).
        let gumbel_scale = if game.round_number() <= 2 { 0.60 } else { 0.25 };
        let gumbels: Vec<f32> = (0..num_edges)
            .map(|_| {
                let u: f32 = rng.random_range(1e-6f32..(1.0 - 1e-6));
                -(-u.ln()).ln() * gumbel_scale
            })
            .collect();

        // Select top m = min(gumbel_max_actions, num_edges) candidates by g + logit.
        let m = self.gumbel_max_actions.min(num_edges);
        let mut active: Vec<usize> = (0..num_edges).collect();
        active.sort_by(|&a, &b| {
            let sa = gumbels[a] + arena[0].edges[a].logit;
            let sb = gumbels[b] + arena[0].edges[b].logit;
            sb.total_cmp(&sa)
        });
        active.truncate(m);

        // Sequential Halving schedule over self.num_sims budget.
        let num_phases = ((m as f32).log2().ceil() as usize).max(1);
        let mut sims_left = self.num_sims;
        for phase in 0..num_phases {
            if active.len() <= 1 || sims_left == 0 {
                break;
            }
            let k = active.len();
            let phases_rem = num_phases - phase;
            let per_cand = if phase + 1 == num_phases {
                (sims_left / k).max(1)
            } else {
                (sims_left / (phases_rem * k)).max(1)
            };
            for _ in 0..per_cand {
                for &ei in &active {
                    if sims_left == 0 {
                        break;
                    }
                    self.run_simulation(
                        game,
                        &mut arena,
                        &mut scratch,
                        &mut path,
                        Some(ei),
                    );
                    sims_left -= 1;
                }
            }
            let max_v =
                arena[0].edges.iter().map(|e| e.visits).max().unwrap_or(0);
            active.sort_by(|&a, &b| {
                let ea = &arena[0].edges[a];
                let eb = &arena[0].edges[b];
                let qa = if ea.visits > 0 {
                    ea.value_sum[curr] / ea.visits as f32
                } else {
                    arena[0].init.value[curr]
                };
                let qb = if eb.visits > 0 {
                    eb.value_sum[curr] / eb.visits as f32
                } else {
                    arena[0].init.value[curr]
                };
                let sa = gumbels[a] + ea.logit + self.sigma(qa, max_v);
                let sb = gumbels[b] + eb.logit + self.sigma(qb, max_v);
                sb.total_cmp(&sa)
            });
            let next_k = (k / 2).max(1);
            active.truncate(next_k);
        }

        // Spend any leftover sims on the top surviving action(s).
        while sims_left > 0 {
            self.run_simulation(
                game,
                &mut arena,
                &mut scratch,
                &mut path,
                Some(active[0]),
            );
            sims_left -= 1;
        }

        let root_node = &arena[0];
        let chosen_move = root_node.edges[active[0]].mv;

        // Compute exact Gumbel completed Q-values and improved policy target.
        let sum_visits = root_node.total_visits as f32;
        let mut visited_prior_sum = 0.0f32;
        let mut weighted_q_sum = 0.0f32;
        let mut max_v = 0u32;
        for e in &root_node.edges {
            if e.visits > 0 {
                visited_prior_sum += e.prior;
                weighted_q_sum +=
                    e.prior * (e.value_sum[curr] / e.visits as f32);
                if e.visits > max_v {
                    max_v = e.visits;
                }
            }
        }
        let v_mix = if visited_prior_sum > 1e-6 {
            (root_node.init.value[curr]
                + (sum_visits / visited_prior_sum) * weighted_q_sum)
                / (1.0 + sum_visits)
        } else {
            root_node.init.value[curr]
        };

        let mut scores = Vec::with_capacity(num_edges);
        let mut max_s = f32::NEG_INFINITY;
        for e in &root_node.edges {
            let q_comp = if e.visits > 0 {
                e.value_sum[curr] / e.visits as f32
            } else {
                v_mix
            };
            let s = e.logit + self.sigma(q_comp, max_v);
            scores.push((e.action_id as usize, s));
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_exp = 0.0f32;
        let mut improved_policy = [0.0f32; ACTION_SPACE];
        for &(aid, s) in &scores {
            let p = (s - max_s).exp();
            improved_policy[aid] = p;
            sum_exp += p;
        }
        let inv = 1.0 / sum_exp.max(1e-12);
        for &(aid, _) in &scores {
            improved_policy[aid] *= inv;
        }

        // Compute search-backed pure root win probabilities & margins (rotated
        // to `curr`), weighted by `improved_policy` over visited edges.
        let mut root_wp_abs = [0.0f32; 4];
        let mut root_m_abs = [0.0f32; 4];
        let mut w_sum = 0.0f32;
        for e in &root_node.edges {
            if e.visits > 0 {
                let w = improved_policy[e.action_id as usize];
                let inv_v = 1.0 / e.visits as f32;
                for p in 0..n {
                    root_wp_abs[p] += w * e.win_prob_sum[p] * inv_v;
                    root_m_abs[p] += w * e.margin_sum[p] * inv_v;
                }
                w_sum += w;
            }
        }
        let mut root_win_probs = [0.0f32; 4];
        let mut root_margins = [0.0f32; 4];
        let mut wp_sum = 0.0f32;
        for slot in 0..n {
            let p = (curr + slot) % n;
            let (raw_wp, raw_m) = if w_sum > 1e-6 {
                (root_wp_abs[p] / w_sum, root_m_abs[p] / w_sum)
            } else {
                (root_node.init.win_prob[p], root_node.init.margin[p])
            };
            let clamped = raw_wp.max(0.0);
            root_win_probs[slot] = clamped;
            root_margins[slot] = raw_m;
            wp_sum += clamped;
        }
        if wp_sum > 1e-6 {
            for dst in root_win_probs.iter_mut().take(n) {
                *dst /= wp_sum;
            }
        } else {
            for dst in root_win_probs.iter_mut().take(n) {
                *dst = 1.0 / n as f32;
            }
        }

        GumbelSearchResult {
            chosen_move,
            improved_policy,
            legal_mask,
            root_win_probs,
            root_margins,
        }
    }
}

impl Agent for MctsAgent {
    fn choose_action(&self, game: &GameState) -> Move {
        let mut scratch = self.net.new_scratch();
        let root = self.expand_node(game, &mut scratch);
        if root.edges.len() == 1 {
            return root.edges[0].mv;
        }
        if self.num_sims <= 1 {
            // Pure policy prior argmax when num_sims == 1.
            return root
                .edges
                .iter()
                .max_by(|a, b| a.logit.total_cmp(&b.logit))
                .unwrap()
                .mv;
        }
        let curr = root.curr_player;
        let mut arena = Vec::with_capacity(self.num_sims + 2);
        arena.push(root);
        let mut path: Vec<(usize, usize)> = Vec::with_capacity(24);
        for _ in 0..self.num_sims {
            self.run_simulation(
                game,
                &mut arena,
                &mut scratch,
                &mut path,
                None,
            );
        }
        arena[0]
            .edges
            .iter()
            .max_by(|a, b| {
                a.visits.cmp(&b.visits).then_with(|| {
                    let qa = if a.visits > 0 {
                        a.value_sum[curr] / a.visits as f32
                    } else {
                        f32::NEG_INFINITY
                    };
                    let qb = if b.visits > 0 {
                        b.value_sum[curr] / b.visits as f32
                    } else {
                        f32::NEG_INFINITY
                    };
                    qa.total_cmp(&qb)
                })
            })
            .unwrap()
            .mv
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::triaxial_net::default_triaxial_net;
    use crate::colors::Color;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn gumbel_root_win_probs_are_pure_without_margin_shaping() {
        let net = default_triaxial_net();
        let agent = MctsAgent::new(Arc::clone(&net), 16);
        let mut rng = ChaCha8Rng::seed_from_u64(123);

        // 1. Single-legal-move root: root_win_probs must equal exact net.win_probs,
        //    with zero margin-shaping tie-breaker leakage even when margin is large.
        let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
        gs.start_round();
        // Give player 0 a large lead so network predicts a big margin.
        gs.players[0].played_tiles[0] = [true, true, true, true, false];
        gs.players[0].played_tiles[1] = [true, true, true, true, false];
        // Play turns until a player has only 1 legal move, or verify directly
        // via a custom state where only 1 move exists in center and all rows
        // already contain that color.
        // Force a 1-move state: empty all factories, leave 1 Blue in center,
        // and mark Blue played in all 5 rows for curr player so only trash is legal.
        let mut json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&gs).unwrap()).unwrap();
        for f in json["factories"].as_array_mut().unwrap() {
            *f = serde_json::json!([]);
        }
        json["center"] = serde_json::json!({"Blue": 1});
        let mut gs_one: GameState = serde_json::from_value(json).unwrap();
        let curr = gs_one.curr_player_idx;
        for (r, row) in gs_one.players[curr].played_tiles.iter_mut().enumerate()
        {
            let col = crate::player_state::played_column(r, Color::Blue);
            row[col] = true;
        }
        assert_eq!(gs_one.canonical_legal_actions().len(), 1);

        let expected = net.evaluate_game(&gs_one);
        let sr = agent.search_gumbel(&gs_one, &mut rng);
        for slot in 0..2 {
            assert!(
                (sr.root_win_probs[slot] - expected.win_probs[slot]).abs()
                    < 1e-6,
                "slot {slot}: got {}, expected {} (mcts_value was {})",
                sr.root_win_probs[slot],
                expected.win_probs[slot],
                expected.mcts_value(slot),
            );
        }

        // 2. Multi-move terminal root: player 0 has already completed row 0 (triggers
        //    game end on finish_round) and leads by a huge margin; exact terminal
        //    win_probs must be [1.0, 0.0] with zero margin-shaping distortion.
        let mut json2: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&gs_one).unwrap())
                .unwrap();
        json2["center"] = serde_json::json!({"Blue": 1});
        // Make player 0 overwhelmingly ahead so player 0 wins regardless of move.
        json2["players"][0]["scores"] = serde_json::json!([40]);
        let mut gs_term: GameState = serde_json::from_value(json2).unwrap();
        gs_term.curr_player_idx = 0;
        gs_term.players[0].played_tiles[0] = [true, true, true, true, true];
        gs_term.players[0].played_tiles[1] = [true, true, true, true, false];
        // Allow 2 legal moves (row 4 + trash) for Blue so search_gumbel runs sims.
        let blue_col_r4 = crate::player_state::played_column(4, Color::Blue);
        gs_term.players[0].played_tiles[4][blue_col_r4] = false;
        assert!(gs_term.canonical_legal_actions().len() >= 2);
        let sr_term = agent.search_gumbel(&gs_term, &mut rng);
        assert!(
            (sr_term.root_win_probs[0] - 1.0).abs() < 1e-6,
            "expected pure 1.0, got {}",
            sr_term.root_win_probs[0]
        );
        assert!(
            sr_term.root_win_probs[1].abs() < 1e-6,
            "expected pure 0.0, got {}",
            sr_term.root_win_probs[1]
        );

        // 3. Non-terminal round-end leaf rotates to `start_player_idx()` even when
        //    a different player makes the final move of the round.
        let mut json3: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&gs_one).unwrap())
                .unwrap();
        json3["center"] = serde_json::json!({"Blue": 1});
        let mut gs_round_end: GameState =
            serde_json::from_value(json3).unwrap();
        // Reset wall so finish_round does NOT end the game, and allow 2 legal moves
        // for curr_player (player 1) while start_player_idx is player 0.
        for p in &mut gs_round_end.players {
            p.played_tiles = [[false; 5]; 5];
        }
        let other = 1 - gs_round_end.start_player_idx();
        gs_round_end.curr_player_idx = other;
        assert_ne!(
            gs_round_end.curr_player_idx,
            gs_round_end.start_player_idx()
        );
        // Restrict to 2 legal moves (row 0 + trash) by blocking rows 1..5 for Blue.
        for (r, row) in gs_round_end.players[other]
            .played_tiles
            .iter_mut()
            .enumerate()
            .skip(1)
        {
            let col = crate::player_state::played_column(r, Color::Blue);
            row[col] = true;
        }
        let legal_re = gs_round_end.canonical_legal_actions();
        assert_eq!(legal_re.len(), 2);

        // Compute the exact expected post-round pure win_probs for each move
        // rotated to start_player_idx, then converted to root `other`'s slot order.
        let mut scratch = net.new_scratch();
        let mut exp_by_aid = std::collections::HashMap::new();
        for &(aid, mv) in &legal_re {
            let mut next = gs_round_end.clone();
            assert!(next.take_turn(&mv).unwrap());
            assert!(!next.finish_round().unwrap());
            let start = next.start_player_idx();
            let raw = extract_raw_state(&next, start);
            let out = net.evaluate_raw_with_policy_mode(
                &raw,
                &mut scratch,
                PolicyMode::None,
            );
            let abs = MctsAgent::rotated_to_abs(&out, start, 2);
            exp_by_aid
                .insert(aid, [abs.win_prob[other], abs.win_prob[1 - other]]);
        }
        let sr_re = agent.search_gumbel(&gs_round_end, &mut rng);
        let mut exp_wp = [0.0f32; 2];
        for &(aid, _) in &legal_re {
            let w = sr_re.improved_policy[aid];
            let wp = exp_by_aid[&aid];
            exp_wp[0] += w * wp[0];
            exp_wp[1] += w * wp[1];
        }
        for slot in 0..2 {
            assert!(
                (sr_re.root_win_probs[slot] - exp_wp[slot]).abs() < 1e-5,
                "post-round leaf slot {slot}: got {}, expected {}",
                sr_re.root_win_probs[slot],
                exp_wp[slot]
            );
        }
    }

    #[test]
    fn terminal_exact_tie_and_row_tiebreak_win_probs_are_unshaped() {
        let net = default_triaxial_net();
        let agent = MctsAgent::new(Arc::clone(&net), 12);
        let mut rng = ChaCha8Rng::seed_from_u64(314);

        let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
        gs.start_round();
        let mut json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&gs).unwrap()).unwrap();
        for f in json["factories"].as_array_mut().unwrap() {
            *f = serde_json::json!([]);
        }
        json["center"] = serde_json::json!({"Blue": 1});
        // Both players have identical 1 full row (row 0) and equal scores -> exact 0.5 / 0.5 tie
        // when player 0 puts the last Blue into row 1 (incomplete, 0 pts, 0 penalty).
        json["players"][0]["scores"] = serde_json::json!([20]);
        json["players"][1]["scores"] = serde_json::json!([20]);
        let mut gs_tie: GameState =
            serde_json::from_value(json.clone()).unwrap();
        gs_tie.curr_player_idx = 0;
        for p in &mut gs_tie.players {
            p.played_tiles = [[false; 5]; 5];
            p.played_tiles[0] = [true, true, true, true, true];
            // Block Blue in rows 2, 3, 4 so only row 1 (exact tie) and trash (-1 -> loss) exist.
            for (r, row) in p.played_tiles.iter_mut().enumerate().skip(2) {
                row[crate::player_state::played_column(r, Color::Blue)] = true;
            }
        }
        // Check exact_terminal_value directly on both exact tie and full-row tiebreak.
        let mut after_row1 = gs_tie.clone();
        let mv_row1 = Move {
            factory_idx: 0,
            color: Color::Blue,
            working_row: 1,
        };
        assert!(after_row1.take_turn(&mv_row1).unwrap());
        assert!(after_row1.finish_round().unwrap());
        let tie_leaf = MctsAgent::exact_terminal_value(&after_row1);
        assert_eq!(tie_leaf.win_prob[0], 0.5);
        assert_eq!(tie_leaf.win_prob[1], 0.5);
        assert_eq!(tie_leaf.margin[0], 0.0);

        // Score tie broken by completed rows (player 0 has 1 full row, player 1 has 0 full rows
        // with +2 extra base score to tie on total score) -> pure [1.0, 0.0] despite margin = +0.5!
        let mut gs_tb: GameState = serde_json::from_value(json).unwrap();
        gs_tb.curr_player_idx = 0;
        gs_tb.players[0].played_tiles = [[false; 5]; 5];
        gs_tb.players[0].played_tiles[0] = [true, true, true, true, true]; // +2 row bonus -> 22
        gs_tb.players[1].played_tiles = [[false; 5]; 5];
        // Give player 1 +2 score so total scores tie at 22 vs 22, but player 0 wins on full rows!
        let mut tb_json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&gs_tb).unwrap())
                .unwrap();
        tb_json["players"][1]["scores"] = serde_json::json!([22]);
        let mut gs_tb: GameState = serde_json::from_value(tb_json).unwrap();
        for (r, row) in
            gs_tb.players[0].played_tiles.iter_mut().enumerate().skip(2)
        {
            row[crate::player_state::played_column(r, Color::Blue)] = true;
        }
        let mut after_tb = gs_tb.clone();
        assert!(after_tb.take_turn(&mv_row1).unwrap());
        assert!(after_tb.finish_round().unwrap());
        assert_eq!(after_tb.players[0].score(), after_tb.players[1].score());
        let tb_leaf = MctsAgent::exact_terminal_value(&after_tb);
        assert_eq!(tb_leaf.win_prob[0], 1.0);
        assert_eq!(tb_leaf.win_prob[1], 0.0);
        assert_eq!(tb_leaf.margin[0], 0.5);

        // Verify search_gumbel returns a valid probability distribution on gs_tie.
        let sr = agent.search_gumbel(&gs_tie, &mut rng);
        assert!(
            (sr.root_win_probs[0] + sr.root_win_probs[1] - 1.0).abs() < 1e-5
        );
        assert!(sr.root_win_probs[0] >= 0.0 && sr.root_win_probs[1] >= 0.0);
    }

    #[test]
    fn mcts_choose_action_is_deterministic_and_preserves_state() {
        let net = default_triaxial_net();
        let agent = MctsAgent::new(Arc::clone(&net), 24);
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        for names in [&["A", "B"][..], &["A", "B", "C", "D"][..]] {
            let mut gs = GameState::new(names, &mut rng).unwrap();
            gs.start_round();
            let before = serde_json::to_string(&gs).unwrap();
            let mv1 = agent.choose_action(&gs);
            let mv2 = agent.choose_action(&gs);
            assert_eq!(mv1.factory_idx, mv2.factory_idx);
            assert_eq!(mv1.color, mv2.color);
            assert_eq!(mv1.working_row, mv2.working_row);
            assert_eq!(serde_json::to_string(&gs).unwrap(), before);
        }
    }
}
