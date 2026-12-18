use crate::agent::triaxial_net::{
    RAW_STATE_DIM, TriAxialNet, extract_raw_state,
};
use crate::agent::{Agent, MctsAgent, create_agent_by_index};
use crate::game_state::{self, ACTION_SPACE};
use crate::player_move;
use crate::player_state::all_bonuses;
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use std::sync::Arc;

#[pyclass]
struct BlauState {
    gs: game_state::GameState,
}

#[pymethods]
impl BlauState {
    #[new]
    fn new(names: Vec<String>) -> PyResult<Self> {
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let mut rng = rand::rng();
        let gs = game_state::GameState::new(&name_refs, &mut rng)
            .map_err(PyValueError::new_err)?;
        Ok(Self { gs })
    }

    fn start_round(&mut self) {
        self.gs.start_round();
    }

    fn do_move(&mut self, m: &BlauMove) -> PyResult<bool> {
        self.gs.take_turn(&m.pm).map_err(PyValueError::new_err)
    }

    fn finish_round(&mut self) -> PyResult<bool> {
        self.gs.finish_round().map_err(PyValueError::new_err)
    }

    fn __str__(&self) -> String {
        format!("{:?}", self.gs)
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.gs)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn curr_player_idx(&self) -> usize {
        self.gs.curr_player_idx
    }

    fn players(&self) -> Vec<(String, i32)> {
        self.gs
            .players
            .iter()
            .map(|p| (p.display_name.clone(), p.score()))
            .collect()
    }

    fn is_finished(&self) -> bool {
        self.gs.is_finished()
    }

    fn terminal_margin(&self, player_idx: usize) -> PyResult<f64> {
        if player_idx >= self.gs.players.len() {
            return Err(PyIndexError::new_err("player_idx out of range"));
        }
        Ok(self.gs.terminal_margin(player_idx))
    }
}

#[pyclass(frozen)]
struct BlauMove {
    pm: player_move::Move,
}

#[pymethods]
impl BlauMove {
    #[new]
    fn new(
        factory_idx: usize,
        cidx: usize,
        working_row: usize,
    ) -> PyResult<Self> {
        let color = cidx
            .try_into()
            .map_err(|_| PyValueError::new_err("Invalid color"))?;
        let pm = player_move::Move {
            factory_idx,
            color,
            working_row,
        };
        Ok(Self { pm })
    }

    #[getter]
    fn factory_idx(&self) -> usize {
        self.pm.factory_idx
    }

    #[getter]
    fn color(&self) -> usize {
        self.pm.color as usize
    }

    #[getter]
    fn working_row(&self) -> usize {
        self.pm.working_row
    }

    fn __str__(&self) -> String {
        format!("{:?}", self.pm)
    }
}

#[pyclass(frozen)]
struct BlauAgent {
    ga: Arc<dyn Agent + Send + Sync>,
}

#[pymethods]
impl BlauAgent {
    #[new]
    fn new(difficulty: usize) -> Self {
        Self {
            ga: Arc::from(create_agent_by_index(difficulty)),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (spec_json, num_sims = 64, c_puct = 1.25))]
    fn from_triaxial_json(
        spec_json: &str,
        num_sims: usize,
        c_puct: f32,
    ) -> PyResult<Self> {
        let net = Arc::new(
            TriAxialNet::from_json(spec_json).map_err(PyValueError::new_err)?,
        );
        let agent = MctsAgent::new(net, num_sims).with_c_puct(c_puct);
        Ok(Self {
            ga: Arc::new(agent),
        })
    }

    fn choose_action(&self, game: PyRef<'_, BlauState>) -> BlauMove {
        BlauMove {
            pm: self.ga.choose_action(&game.gs),
        }
    }
}

type SingleGameResult = (Vec<i32>, Vec<f64>);
type BatchGameResult = (Vec<Vec<i32>>, Vec<Vec<f64>>);

fn run_single_game(
    agents: &[Arc<dyn Agent + Send + Sync>],
    rng: &mut impl rand::Rng,
) -> Result<SingleGameResult, String> {
    let n = agents.len();
    let names: Vec<String> = (0..n).map(|i| format!("P{i}")).collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut gs = game_state::GameState::new(&name_refs, rng)?;
    loop {
        gs.start_round();
        loop {
            let mv = agents[gs.curr_player_idx].choose_action(&gs);
            if gs.take_turn(&mv)? {
                break;
            }
        }
        if gs.finish_round()? {
            break;
        }
    }
    let scores: Vec<i32> = gs.players.iter().map(|p| p.score()).collect();
    let margins: Vec<f64> = (0..n).map(|p| gs.terminal_margin(p)).collect();
    Ok((scores, margins))
}

#[pyfunction]
#[pyo3(signature = (matchups, num_threads = None))]
fn play_matchups(
    py: Python<'_>,
    matchups: Vec<Vec<PyRef<'_, BlauAgent>>>,
    num_threads: Option<usize>,
) -> PyResult<BatchGameResult> {
    if matchups.is_empty() {
        return Ok((vec![], vec![]));
    }
    let mut rust_matchups: Vec<Vec<Arc<dyn Agent + Send + Sync>>> =
        Vec::with_capacity(matchups.len());
    for m in matchups {
        if m.is_empty() {
            return Err(PyValueError::new_err(
                "Each matchup must contain at least one agent.",
            ));
        }
        rust_matchups.push(m.into_iter().map(|a| Arc::clone(&a.ga)).collect());
    }
    let threads = num_threads
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
        })
        .clamp(1, rust_matchups.len());

    let result: Result<BatchGameResult, String> = py.detach(|| {
        let chunk_size = rust_matchups.len().div_ceil(threads);
        let chunk_results: Vec<Result<BatchGameResult, String>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = rust_matchups
                    .chunks(chunk_size)
                    .map(|chunk| {
                        s.spawn(move || {
                            let mut rng = rand::rng();
                            let mut scores = Vec::with_capacity(chunk.len());
                            let mut margins = Vec::with_capacity(chunk.len());
                            for agents in chunk {
                                let (sc, mg) =
                                    run_single_game(agents, &mut rng)?;
                                scores.push(sc);
                                margins.push(mg);
                            }
                            Ok((scores, margins))
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .map_err(|_| "worker thread panicked".to_string())?
                    })
                    .collect()
            });

        let mut all_scores = Vec::with_capacity(rust_matchups.len());
        let mut all_margins = Vec::with_capacity(rust_matchups.len());
        for res in chunk_results {
            let (sc, mg) = res?;
            all_scores.extend(sc);
            all_margins.extend(mg);
        }
        Ok((all_scores, all_margins))
    });

    result.map_err(PyValueError::new_err)
}

type TriAxialEvalResult = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Evaluates a flat batch of `B * RAW_STATE_DIM` floats with `TriAxialNet`
/// (used to verify exact numerical parity between Rust and JAX).
#[pyfunction]
fn triaxial_eval_raw(
    spec_json: &str,
    raw_flat: Vec<f32>,
) -> PyResult<TriAxialEvalResult> {
    if !raw_flat.len().is_multiple_of(RAW_STATE_DIM) {
        return Err(PyValueError::new_err(format!(
            "raw_flat length must be a multiple of {RAW_STATE_DIM}"
        )));
    }
    let net =
        TriAxialNet::from_json(spec_json).map_err(PyValueError::new_err)?;
    let n = raw_flat.len() / RAW_STATE_DIM;
    let mut logits = Vec::with_capacity(n * ACTION_SPACE);
    let mut wins = Vec::with_capacity(n * 4);
    let mut margins = Vec::with_capacity(n * 4);
    let mut scratch = net.new_scratch();
    for arr in raw_flat.as_chunks::<RAW_STATE_DIM>().0 {
        let out = net.evaluate_raw_with_scratch(arr, &mut scratch);
        logits.extend_from_slice(&out.policy_logits);
        wins.extend_from_slice(&out.win_probs);
        margins.extend_from_slice(&out.margins);
    }
    Ok((logits, wins, margins))
}

#[derive(Default)]
struct AzChunk {
    num_players: Vec<u8>,
    raw_flat: Vec<f32>,
    legal_flat: Vec<f32>,
    pi_flat: Vec<f32>,
    win_flat: Vec<f32>,
    margin_flat: Vec<f32>,
    rdelta_flat: Vec<f32>,
    bonus_flat: Vec<f32>,
}

type AzDatasetResult = (
    Vec<u8>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
);

struct AzTurnRec {
    raw: [f32; RAW_STATE_DIM],
    legal: [f32; ACTION_SPACE],
    pi: [f32; ACTION_SPACE],
    curr_player: usize,
    rdelta_rot: [f32; 4],
    root_win_probs: Option<[f32; 4]>,
    root_margins: Option<[f32; 4]>,
}

fn winner_shares(gs: &game_state::GameState) -> [f32; 4] {
    let n = gs.players.len();
    let best_key = gs
        .players
        .iter()
        .map(|p| (p.score(), p.num_full_rows()))
        .max()
        .unwrap();
    let winners = gs
        .players
        .iter()
        .filter(|p| (p.score(), p.num_full_rows()) == best_key)
        .count() as f32;
    let share = 1.0 / winners.max(1.0);
    let mut out = [0.0f32; 4];
    for (p, slot) in out.iter_mut().take(n).enumerate() {
        if (gs.players[p].score(), gs.players[p].num_full_rows()) == best_key {
            *slot = share;
        }
    }
    out
}

/// Backfills per-round score deltas (stripping end-of-game bonuses on the
/// final round so they are not double-counted alongside the bonus head) and
/// appends an empty-table post-round value sample when the game continues
/// (matching the post-round leaves evaluated during MCTS).
fn finalize_round_records(
    gs: &game_state::GameState,
    done: bool,
    scores_before: &[i32],
    records: &mut Vec<AzTurnRec>,
    round_start: usize,
) {
    let n = gs.players.len();
    let mut round_deltas = [0.0f32; 4];
    for p in 0..n {
        let end_bonus = if done {
            all_bonuses(&gs.players[p].played_tiles)
        } else {
            0
        };
        round_deltas[p] =
            (gs.players[p].score() - scores_before[p] - end_bonus) as f32;
    }
    for rec in &mut records[round_start..] {
        for slot in 0..n {
            let p = (rec.curr_player + slot) % n;
            rec.rdelta_rot[slot] = round_deltas[p];
        }
    }
    if !done {
        let start = gs.start_player_idx();
        records.push(AzTurnRec {
            raw: extract_raw_state(gs, start),
            legal: [0.0; ACTION_SPACE],
            pi: [0.0; ACTION_SPACE],
            curr_player: start,
            rdelta_rot: [0.0; 4],
            root_win_probs: None,
            root_margins: None,
        });
    }
}

fn push_az_game_records(
    out: &mut AzChunk,
    gs: &game_state::GameState,
    records: Vec<AzTurnRec>,
) {
    let n = gs.players.len();
    let wins_abs = winner_shares(gs);
    let mut margins_abs = [0.0f32; 4];
    let mut bonuses_abs = [0.0f32; 4];
    for p in 0..n {
        margins_abs[p] = gs.terminal_margin(p) as f32;
        bonuses_abs[p] = all_bonuses(&gs.players[p].played_tiles) as f32;
    }
    for rec in records {
        let curr = rec.curr_player;
        let mut win_rot = [0.0f32; 4];
        let mut margin_rot = [0.0f32; 4];
        let mut bonus_rot = [0.0f32; 4];
        for slot in 0..n {
            let p = (curr + slot) % n;
            win_rot[slot] = if let Some(rw) = rec.root_win_probs {
                0.65 * wins_abs[p] + 0.35 * rw[slot]
            } else {
                wins_abs[p]
            };
            margin_rot[slot] = if let Some(rm) = rec.root_margins {
                0.65 * margins_abs[p] + 0.35 * rm[slot]
            } else {
                margins_abs[p]
            };
            bonus_rot[slot] = bonuses_abs[p];
        }
        out.num_players.push(n as u8);
        out.raw_flat.extend_from_slice(&rec.raw);
        out.legal_flat.extend_from_slice(&rec.legal);
        out.pi_flat.extend_from_slice(&rec.pi);
        out.win_flat.extend_from_slice(&win_rot);
        out.margin_flat.extend_from_slice(&margin_rot);
        out.rdelta_flat.extend_from_slice(&rec.rdelta_rot);
        out.bonus_flat.extend_from_slice(&bonus_rot);
    }
}

fn merge_az_chunks(
    chunks: Vec<Result<AzChunk, String>>,
) -> Result<AzDatasetResult, String> {
    let mut merged = AzChunk::default();
    for res in chunks {
        let c = res?;
        merged.num_players.extend(c.num_players);
        merged.raw_flat.extend(c.raw_flat);
        merged.legal_flat.extend(c.legal_flat);
        merged.pi_flat.extend(c.pi_flat);
        merged.win_flat.extend(c.win_flat);
        merged.margin_flat.extend(c.margin_flat);
        merged.rdelta_flat.extend(c.rdelta_flat);
        merged.bonus_flat.extend(c.bonus_flat);
    }
    Ok((
        merged.num_players,
        merged.raw_flat,
        merged.legal_flat,
        merged.pi_flat,
        merged.win_flat,
        merged.margin_flat,
        merged.rdelta_flat,
        merged.bonus_flat,
    ))
}

/// Collects supervised imitation + multi-player value training samples from
/// existing agents (used to warm-start `TriAxialNet` before Gumbel RL).
#[pyfunction]
#[pyo3(signature = (matchups, num_threads = None))]
fn collect_imitation_data(
    py: Python<'_>,
    matchups: Vec<Vec<PyRef<'_, BlauAgent>>>,
    num_threads: Option<usize>,
) -> PyResult<AzDatasetResult> {
    if matchups.is_empty() {
        return Ok((
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        ));
    }
    let mut rust_matchups: Vec<Vec<Arc<dyn Agent + Send + Sync>>> =
        Vec::with_capacity(matchups.len());
    for m in matchups {
        if m.is_empty() {
            return Err(PyValueError::new_err("Empty matchup"));
        }
        rust_matchups.push(m.into_iter().map(|a| Arc::clone(&a.ga)).collect());
    }
    let threads = num_threads
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
        })
        .clamp(1, rust_matchups.len());

    let res: Result<AzDatasetResult, String> = py.detach(|| {
        let chunk_size = rust_matchups.len().div_ceil(threads);
        let chunks: Vec<Result<AzChunk, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = rust_matchups
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        let mut rng = rand::rng();
                        let mut out = AzChunk::default();
                        for agents in chunk {
                            let n = agents.len();
                            let names: Vec<String> =
                                (0..n).map(|i| format!("P{i}")).collect();
                            let name_refs: Vec<&str> =
                                names.iter().map(String::as_str).collect();
                            let mut gs = game_state::GameState::new(
                                &name_refs, &mut rng,
                            )?;
                            let mut records: Vec<AzTurnRec> = Vec::new();
                            loop {
                                let scores_before: Vec<i32> = gs
                                    .players
                                    .iter()
                                    .map(|p| p.score())
                                    .collect();
                                let round_start = records.len();
                                gs.start_round();
                                loop {
                                    let curr = gs.curr_player_idx;
                                    let raw = extract_raw_state(&gs, curr);
                                    let legal_acts =
                                        gs.canonical_legal_actions();
                                    let mut legal = [0.0f32; ACTION_SPACE];
                                    for &(aid, _) in &legal_acts {
                                        legal[aid] = 1.0;
                                    }
                                    let mv = agents[curr].choose_action(&gs);
                                    let aid = gs
                                        .move_to_canonical_action(&mv)
                                        .ok_or("Invalid canonical action")?;
                                    let mut pi = [0.0f32; ACTION_SPACE];
                                    pi[aid] = 1.0;
                                    records.push(AzTurnRec {
                                        raw,
                                        legal,
                                        pi,
                                        curr_player: curr,
                                        rdelta_rot: [0.0; 4],
                                        root_win_probs: None,
                                        root_margins: None,
                                    });
                                    if gs.take_turn(&mv)? {
                                        break;
                                    }
                                }
                                let done = gs.finish_round()?;
                                finalize_round_records(
                                    &gs,
                                    done,
                                    &scores_before,
                                    &mut records,
                                    round_start,
                                );
                                if done {
                                    break;
                                }
                            }
                            push_az_game_records(&mut out, &gs, records);
                        }
                        Ok(out)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| "worker thread panicked".to_string())?
                })
                .collect()
        });
        merge_az_chunks(chunks)
    });
    res.map_err(PyValueError::new_err)
}

/// Plays `num_games` mixed 2p/3p/4p Gumbel MCTS self-play games in parallel
/// using `TriAxialNet` and returns `(num_players, raw, legal_mask, pi_improved,
/// win_rot, margin_rot, rdelta_rot, bonus_rot)` for AlphaZero training.
#[pyfunction]
#[pyo3(signature = (
    spec_json,
    num_games,
    num_sims = 48,
    gumbel_max_actions = 12,
    c_puct = 1.25,
    num_threads = None,
))]
fn play_alphazero_selfplay(
    py: Python<'_>,
    spec_json: &str,
    num_games: usize,
    num_sims: usize,
    gumbel_max_actions: usize,
    c_puct: f32,
    num_threads: Option<usize>,
) -> PyResult<AzDatasetResult> {
    if num_games == 0 {
        return Ok((
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        ));
    }
    let net = Arc::new(
        TriAxialNet::from_json(spec_json).map_err(PyValueError::new_err)?,
    );
    let agent = Arc::new(
        MctsAgent::new(net, num_sims)
            .with_c_puct(c_puct)
            .with_gumbel_max_actions(gumbel_max_actions),
    );
    // [2, 2, 3, 4] balances total training turns (~37% 2p / 27% 3p / 37% 4p)
    // since 2p games have ~half as many turns as 4p games.
    let player_counts: Vec<usize> =
        (0..num_games).map(|i| [2, 2, 3, 4][i % 4]).collect();
    let threads = num_threads
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
        })
        .clamp(1, num_games);

    let res: Result<AzDatasetResult, String> = py.detach(|| {
        let chunk_size = num_games.div_ceil(threads);
        let chunks: Vec<Result<AzChunk, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = player_counts
                .chunks(chunk_size)
                .map(|chunk| {
                    let ag = Arc::clone(&agent);
                    s.spawn(move || {
                        let mut rng = rand::rng();
                        let mut out = AzChunk::default();
                        for &n in chunk {
                            let names: Vec<String> =
                                (0..n).map(|i| format!("P{i}")).collect();
                            let name_refs: Vec<&str> =
                                names.iter().map(String::as_str).collect();
                            let mut gs = game_state::GameState::new(
                                &name_refs, &mut rng,
                            )?;
                            let mut records: Vec<AzTurnRec> = Vec::new();
                            loop {
                                let scores_before: Vec<i32> = gs
                                    .players
                                    .iter()
                                    .map(|p| p.score())
                                    .collect();
                                let round_start = records.len();
                                gs.start_round();
                                loop {
                                    let curr = gs.curr_player_idx;
                                    let raw = extract_raw_state(&gs, curr);
                                    let sr = ag.search_gumbel(&gs, &mut rng);
                                    records.push(AzTurnRec {
                                        raw,
                                        legal: sr.legal_mask,
                                        pi: sr.improved_policy,
                                        curr_player: curr,
                                        rdelta_rot: [0.0; 4],
                                        root_win_probs: Some(sr.root_win_probs),
                                        root_margins: Some(sr.root_margins),
                                    });
                                    if gs.take_turn(&sr.chosen_move)? {
                                        break;
                                    }
                                }
                                let done = gs.finish_round()?;
                                finalize_round_records(
                                    &gs,
                                    done,
                                    &scores_before,
                                    &mut records,
                                    round_start,
                                );
                                if done {
                                    break;
                                }
                            }
                            push_az_game_records(&mut out, &gs, records);
                        }
                        Ok(out)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| "worker thread panicked".to_string())?
                })
                .collect()
        });
        merge_az_chunks(chunks)
    });
    res.map_err(PyValueError::new_err)
}

#[pymodule]
fn blau(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__doc__", "Blau's core game logic.")?;
    m.add("RAW_STATE_DIM", RAW_STATE_DIM)?;
    m.add("ACTION_SPACE", ACTION_SPACE)?;
    m.add_class::<BlauMove>()?;
    m.add_class::<BlauState>()?;
    m.add_class::<BlauAgent>()?;
    m.add_function(wrap_pyfunction!(play_matchups, m)?)?;
    m.add_function(wrap_pyfunction!(triaxial_eval_raw, m)?)?;
    m.add_function(wrap_pyfunction!(collect_imitation_data, m)?)?;
    m.add_function(wrap_pyfunction!(play_alphazero_selfplay, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::triaxial_net::RAW_PLAYER_DIM;
    use crate::colors::Color;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn finalize_round_records_strips_final_bonuses_and_records_post_round() {
        let mut rng = ChaCha8Rng::seed_from_u64(77);
        let mut gs = game_state::GameState::new(&["A", "B"], &mut rng).unwrap();
        gs.start_round();

        // Play out round 1 using valid moves (non-final round).
        let scores_before: Vec<i32> =
            gs.players.iter().map(|p| p.score()).collect();
        let mut records = Vec::new();
        loop {
            let curr = gs.curr_player_idx;
            let raw = extract_raw_state(&gs, curr);
            let legal_acts = gs.canonical_legal_actions();
            let mut legal = [0.0f32; ACTION_SPACE];
            for &(aid, _) in &legal_acts {
                legal[aid] = 1.0;
            }
            let (aid, mv) = legal_acts[0];
            let mut pi = [0.0f32; ACTION_SPACE];
            pi[aid] = 1.0;
            records.push(AzTurnRec {
                raw,
                legal,
                pi,
                curr_player: curr,
                rdelta_rot: [0.0; 4],
                root_win_probs: None,
                root_margins: None,
            });
            if gs.take_turn(&mv).unwrap() {
                break;
            }
        }
        let n_mid = records.len();
        let done = gs.finish_round().unwrap();
        assert!(!done);
        finalize_round_records(&gs, done, &scores_before, &mut records, 0);

        // Non-final round appends exactly one empty-table post-round record
        // rotated to the next round's starting player.
        assert_eq!(records.len(), n_mid + 1);
        let post = records.last().unwrap();
        assert_eq!(post.curr_player, gs.start_player_idx());
        assert_eq!(
            post.raw[58], 1.0,
            "slot 0 must be next round's start player"
        );
        assert!(post.legal.iter().all(|&v| v == 0.0));
        assert!(post.pi.iter().all(|&v| v == 0.0));
        assert_eq!(post.rdelta_rot, [0.0; 4]);
        let table_start = 4 * RAW_PLAYER_DIM;
        assert!(
            post.raw[table_start..table_start + 51]
                .iter()
                .all(|&v| v == 0.0),
            "post-round state must have empty factories and center"
        );

        // Now test a final round where player 0 completes row 0:
        // +5 tile points + +2 row bonus = +7 total score delta, so rdelta must be 5.0!
        let mut gs_end =
            game_state::GameState::new(&["A", "B"], &mut rng).unwrap();
        gs_end.players[0].played_tiles[0] = [true, true, true, true, false];
        gs_end.players[0].add_tiles(0, Color::Purple, 1).unwrap();
        let scores_before_end: Vec<i32> =
            gs_end.players.iter().map(|p| p.score()).collect();
        let mut end_records = vec![AzTurnRec {
            raw: extract_raw_state(&gs_end, 0),
            legal: [1.0; ACTION_SPACE],
            pi: [0.0; ACTION_SPACE],
            curr_player: 0,
            rdelta_rot: [0.0; 4],
            root_win_probs: None,
            root_margins: None,
        }];
        let done_end = gs_end.finish_round().unwrap();
        assert!(done_end);
        assert_eq!(gs_end.players[0].score(), 7);
        assert_eq!(all_bonuses(&gs_end.players[0].played_tiles), 2);
        finalize_round_records(
            &gs_end,
            done_end,
            &scores_before_end,
            &mut end_records,
            0,
        );
        // No post-round record after terminal game end; final-round rdelta strips +2 row bonus.
        assert_eq!(end_records.len(), 1);
        assert_eq!(end_records[0].rdelta_rot[0], 5.0);
        assert_eq!(end_records[0].rdelta_rot[1], 0.0);
    }
}
