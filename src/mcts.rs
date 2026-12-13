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

use crate::agent::Agent;
use crate::game_state::{ACTION_SPACE, GameState};
use crate::player_move::Move;
use crate::triaxial_net::{
    PolicyMode, PolicyValueOutput, TriAxialNet, TriAxialScratch,
};
use crate::value_model::terminal_margin;
use rand::RngExt;
use std::sync::Arc;

struct Edge {
    action_id: u16,
    mv: Move,
    logit: f32,
    prior: f32,
    visits: u32,
    value_sum: [f32; 4],
    margin_sum: [f32; 4],
    child: Option<usize>,
    terminal_value: Option<([f32; 4], [f32; 4])>,
}

struct Node {
    curr_player: usize,
    edges: Vec<Edge>,
    total_visits: u32,
    /// Initial value estimate for all `num_players` in **absolute** player indices.
    value_init: [f32; 4],
    /// Initial predicted margin for all `num_players` in **absolute** player indices.
    margin_init: [f32; 4],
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

    /// Maps rotated network values & margins (`slot 0 = curr_player_idx`) back
    /// to absolute player indices `0..n`.
    fn rotated_to_abs(
        out: &PolicyValueOutput,
        curr_player: usize,
        n: usize,
    ) -> ([f32; 4], [f32; 4]) {
        let mut abs_v = [0.0f32; 4];
        let mut abs_m = [0.0f32; 4];
        for slot in 0..n {
            let p = (curr_player + slot) % n;
            abs_v[p] = out.mcts_value(slot);
            abs_m[p] = out.margins[slot];
        }
        (abs_v, abs_m)
    }

    /// Exact terminal value & margin vectors (absolute player indices `0..n`).
    fn exact_terminal_value(game: &GameState) -> ([f32; 4], [f32; 4]) {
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
        let mut abs_v = [0.0f32; 4];
        let mut abs_m = [0.0f32; 4];
        for p in 0..n {
            let is_win =
                (game.players[p].score(), game.players[p].num_full_rows())
                    == best_key;
            let wp = if is_win { win_share } else { 0.0 };
            let margin = terminal_margin(game, p) as f32;
            abs_v[p] = wp + 0.05 * (margin / 20.0).tanh();
            abs_m[p] = margin;
        }
        (abs_v, abs_m)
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
        let (value_init, margin_init) = Self::rotated_to_abs(&out, curr, n);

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
            value_init,
            margin_init,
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

        let (leaf_val, leaf_mg) = loop {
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
                        node.value_init[curr]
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
                    let out = self.net.evaluate_game_with_policy_mode(
                        &sim_game,
                        scratch,
                        PolicyMode::None,
                    );
                    Self::rotated_to_abs(&out, sim_game.curr_player_idx, n)
                };
                arena[node_idx].edges[edge_idx].terminal_value = Some(v);
                break v;
            } else {
                let child_node = self.expand_node(&sim_game, scratch);
                let v = (child_node.value_init, child_node.margin_init);
                let child_idx = arena.len();
                arena.push(child_node);
                arena[node_idx].edges[edge_idx].child = Some(child_idx);
                break v;
            }
        };

        // Backpropagate leaf_val & leaf_mg to all nodes on path.
        for &(ni, ei) in path.iter() {
            let node = &mut arena[ni];
            node.total_visits += 1;
            let edge = &mut node.edges[ei];
            edge.visits += 1;
            for p in 0..n {
                edge.value_sum[p] += leaf_val[p];
                edge.margin_sum[p] += leaf_mg[p];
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
                let v = root.value_init[p].max(0.0);
                root_win_probs[slot] = v;
                root_margins[slot] = root.margin_init[p];
                sum_wp += v;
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
                    arena[0].value_init[curr]
                };
                let qb = if eb.visits > 0 {
                    eb.value_sum[curr] / eb.visits as f32
                } else {
                    arena[0].value_init[curr]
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
            (root_node.value_init[curr]
                + (sum_visits / visited_prior_sum) * weighted_q_sum)
                / (1.0 + sum_visits)
        } else {
            root_node.value_init[curr]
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

        // Compute search-backed root win probabilities & margins (rotated to `curr`)
        // weighted by the post-search `improved_policy` over visited edges.
        let mut root_v_abs = [0.0f32; 4];
        let mut root_m_abs = [0.0f32; 4];
        let mut w_sum = 0.0f32;
        for e in &root_node.edges {
            if e.visits > 0 {
                let w = improved_policy[e.action_id as usize];
                let inv_v = 1.0 / e.visits as f32;
                for p in 0..n {
                    root_v_abs[p] += w * e.value_sum[p] * inv_v;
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
            let (raw_v, raw_m) = if w_sum > 1e-6 {
                (root_v_abs[p] / w_sum, root_m_abs[p] / w_sum)
            } else {
                (root_node.value_init[p], root_node.margin_init[p])
            };
            let clamped = raw_v.max(0.0);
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
