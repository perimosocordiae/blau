use crate::agent::{AdversarialSearchAgent, Agent, create_agent_by_index};
use crate::game_state::{self, ACTION_SPACE};
use crate::mcts::MctsAgent;
use crate::player_move;
use crate::player_state::all_bonuses;
use crate::triaxial_net::TriAxialNet;
use crate::value_model::{
    FEATURE_NAMES, NUM_FEATURES, RAW_STATE_DIM, ValueModelSpec,
    extract_features, extract_raw_state, terminal_margin,
};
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

    fn features(&self, player_idx: usize) -> PyResult<Vec<f64>> {
        if player_idx >= self.gs.players.len() {
            return Err(PyIndexError::new_err("player_idx out of range"));
        }
        Ok(extract_features(&self.gs, player_idx).to_vec())
    }

    fn terminal_margin(&self, player_idx: usize) -> PyResult<f64> {
        if player_idx >= self.gs.players.len() {
            return Err(PyIndexError::new_err("player_idx out of range"));
        }
        Ok(terminal_margin(&self.gs, player_idx))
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
    #[pyo3(signature = (
        spec_json,
        num_branches = 4,
        search_plies = 3,
        root_branches = None,
        two_player_plies = None,
        tactical_moves = false,
        value_order_interior = false,
    ))]
    fn from_model_json(
        spec_json: &str,
        num_branches: usize,
        search_plies: usize,
        root_branches: Option<usize>,
        two_player_plies: Option<usize>,
        tactical_moves: bool,
        value_order_interior: bool,
    ) -> PyResult<Self> {
        let spec: ValueModelSpec = serde_json::from_str(spec_json)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let model = spec.build().map_err(PyValueError::new_err)?;
        let mut agent =
            AdversarialSearchAgent::new(num_branches, search_plies, model)
                .with_tactical_moves(tactical_moves)
                .with_value_order_interior(value_order_interior);
        if let Some(rb) = root_branches {
            agent = agent.with_root_branches(rb);
        }
        if let Some(tp) = two_player_plies {
            agent = agent.with_two_player_plies(tp);
        }
        Ok(Self {
            ga: Arc::new(agent),
        })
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

type SingleGameResult = (Vec<i32>, Vec<f64>, Vec<Vec<f64>>, Vec<f64>);
type BatchGameResult = (Vec<Vec<i32>>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>);

fn run_single_game(
    agents: &[Arc<dyn Agent + Send + Sync>],
    collect_features: bool,
    collect_mid_round: bool,
    rng: &mut impl rand::Rng,
) -> Result<SingleGameResult, String> {
    let n = agents.len();
    let names: Vec<String> = (0..n).map(|i| format!("P{i}")).collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut gs = game_state::GameState::new(&name_refs, rng)?;
    let mut round_records: Vec<(
        [f64; crate::value_model::NUM_FEATURES],
        usize,
    )> = Vec::new();
    let mut turn_counter = 0usize;
    loop {
        gs.start_round();
        loop {
            let mv = agents[gs.curr_player_idx].choose_action(&gs);
            if gs.take_turn(&mv)? {
                break;
            }
            turn_counter += 1;
            if collect_features
                && collect_mid_round
                && turn_counter.is_multiple_of(2)
            {
                for p in 0..n {
                    round_records.push((extract_features(&gs, p), p));
                }
            }
        }
        if gs.finish_round()? {
            break;
        }
        if collect_features {
            for p in 0..n {
                round_records.push((extract_features(&gs, p), p));
            }
        }
    }
    let scores: Vec<i32> = gs.players.iter().map(|p| p.score()).collect();
    let margins: Vec<f64> = (0..n).map(|p| terminal_margin(&gs, p)).collect();
    let mut features = Vec::with_capacity(round_records.len());
    let mut targets = Vec::with_capacity(round_records.len());
    for (feat, p) in round_records {
        features.push(feat.to_vec());
        targets.push(margins[p]);
    }
    Ok((scores, margins, features, targets))
}

#[pyfunction]
#[pyo3(signature = (matchups, collect_features = false, num_threads = None, collect_mid_round = false))]
fn play_matchups(
    py: Python<'_>,
    matchups: Vec<Vec<PyRef<'_, BlauAgent>>>,
    collect_features: bool,
    num_threads: Option<usize>,
    collect_mid_round: bool,
) -> PyResult<BatchGameResult> {
    if matchups.is_empty() {
        return Ok((vec![], vec![], vec![], vec![]));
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
                            let mut features = Vec::new();
                            let mut targets = Vec::new();
                            for agents in chunk {
                                let (sc, mg, ft, tg) = run_single_game(
                                    agents,
                                    collect_features,
                                    collect_mid_round,
                                    &mut rng,
                                )?;
                                scores.push(sc);
                                margins.push(mg);
                                features.extend(ft);
                                targets.extend(tg);
                            }
                            Ok((scores, margins, features, targets))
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
        let mut all_features = Vec::new();
        let mut all_targets = Vec::new();
        for res in chunk_results {
            let (sc, mg, ft, tg) = res?;
            all_scores.extend(sc);
            all_margins.extend(mg);
            all_features.extend(ft);
            all_targets.extend(tg);
        }
        Ok((all_scores, all_margins, all_features, all_targets))
    });

    result.map_err(PyValueError::new_err)
}

struct PairedRecord {
    feat: [f32; NUM_FEATURES],
    raw: [f32; RAW_STATE_DIM],
    player_idx: usize,
    is_mid: u8,
    round_delta: f32,
}

#[derive(Default)]
struct PairedChunk {
    game_ids: Vec<usize>,
    num_players: Vec<u8>,
    is_mid_round: Vec<u8>,
    feat_flat: Vec<f32>,
    raw_flat: Vec<f32>,
    margins: Vec<f32>,
    wins: Vec<f32>,
    round_deltas: Vec<f32>,
    final_bonuses: Vec<f32>,
}

type PairedDatasetResult = (
    Vec<usize>,
    Vec<u8>,
    Vec<u8>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
);

/// Plays matchups in parallel and records BOTH the 59 hand-crafted features and
/// the 303-dim lossless raw state encoding (plus auxiliary round/bonus targets)
/// on the exact same trajectories for apples-to-apples architecture comparisons.
#[pyfunction]
#[pyo3(signature = (matchups, num_threads = None))]
fn collect_paired_dataset(
    py: Python<'_>,
    matchups: Vec<Vec<PyRef<'_, BlauAgent>>>,
    num_threads: Option<usize>,
) -> PyResult<PairedDatasetResult> {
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
            vec![],
        ));
    }
    let mut rust_matchups: Vec<(usize, Vec<Arc<dyn Agent + Send + Sync>>)> =
        Vec::with_capacity(matchups.len());
    for (gid, m) in matchups.into_iter().enumerate() {
        if m.is_empty() {
            return Err(PyValueError::new_err(
                "Each matchup must contain at least one agent.",
            ));
        }
        rust_matchups
            .push((gid, m.into_iter().map(|a| Arc::clone(&a.ga)).collect()));
    }
    let threads = num_threads
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
        })
        .clamp(1, rust_matchups.len());

    let result: Result<PairedDatasetResult, String> = py.detach(|| {
        let chunk_size = rust_matchups.len().div_ceil(threads);
        let chunks: Vec<Result<PairedChunk, String>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = rust_matchups
                    .chunks(chunk_size)
                    .map(|chunk| {
                        s.spawn(move || {
                            let mut rng = rand::rng();
                            let mut out = PairedChunk::default();
                            for (gid, agents) in chunk {
                                let n = agents.len();
                                let names: Vec<String> =
                                    (0..n).map(|i| format!("P{i}")).collect();
                                let name_refs: Vec<&str> =
                                    names.iter().map(String::as_str).collect();
                                let mut gs = game_state::GameState::new(
                                    &name_refs, &mut rng,
                                )?;
                                let mut records: Vec<PairedRecord> = Vec::new();
                                let mut turn_counter = 0usize;
                                loop {
                                    let scores_before: Vec<i32> = gs
                                        .players
                                        .iter()
                                        .map(|p| p.score())
                                        .collect();
                                    let round_start_idx = records.len();
                                    gs.start_round();
                                    loop {
                                        let mv = agents[gs.curr_player_idx]
                                            .choose_action(&gs);
                                        if gs.take_turn(&mv)? {
                                            break;
                                        }
                                        turn_counter += 1;
                                        if turn_counter.is_multiple_of(2) {
                                            for p in 0..n {
                                                let feat =
                                                    extract_features(&gs, p)
                                                        .map(|v| v as f32);
                                                let raw =
                                                    extract_raw_state(&gs, p);
                                                records.push(PairedRecord {
                                                    feat,
                                                    raw,
                                                    player_idx: p,
                                                    is_mid: 1,
                                                    round_delta: 0.0,
                                                });
                                            }
                                        }
                                    }
                                    let done = gs.finish_round()?;
                                    // Backfill actual round score deltas for mid-round samples.
                                    for rec in &mut records[round_start_idx..] {
                                        let p = rec.player_idx;
                                        rec.round_delta = (gs.players[p]
                                            .score()
                                            - scores_before[p])
                                            as f32;
                                    }
                                    if done {
                                        break;
                                    }
                                    for p in 0..n {
                                        let feat = extract_features(&gs, p)
                                            .map(|v| v as f32);
                                        let raw = extract_raw_state(&gs, p);
                                        records.push(PairedRecord {
                                            feat,
                                            raw,
                                            player_idx: p,
                                            is_mid: 0,
                                            round_delta: 0.0,
                                        });
                                    }
                                }
                                let margins: Vec<f32> = (0..n)
                                    .map(|p| terminal_margin(&gs, p) as f32)
                                    .collect();
                                let wins: Vec<f32> = margins
                                    .iter()
                                    .map(|&m| {
                                        if m > 0.0 {
                                            1.0
                                        } else if m == 0.0 {
                                            0.5
                                        } else {
                                            0.0
                                        }
                                    })
                                    .collect();
                                let bonuses: Vec<f32> = gs
                                    .players
                                    .iter()
                                    .map(|p| {
                                        all_bonuses(&p.played_tiles) as f32
                                    })
                                    .collect();
                                for rec in records {
                                    let p = rec.player_idx;
                                    out.game_ids.push(*gid);
                                    out.num_players.push(n as u8);
                                    out.is_mid_round.push(rec.is_mid);
                                    out.feat_flat.extend_from_slice(&rec.feat);
                                    out.raw_flat.extend_from_slice(&rec.raw);
                                    out.margins.push(margins[p]);
                                    out.wins.push(wins[p]);
                                    out.round_deltas.push(rec.round_delta);
                                    out.final_bonuses.push(bonuses[p]);
                                }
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

        let mut merged = PairedChunk::default();
        for res in chunks {
            let c = res?;
            merged.game_ids.extend(c.game_ids);
            merged.num_players.extend(c.num_players);
            merged.is_mid_round.extend(c.is_mid_round);
            merged.feat_flat.extend(c.feat_flat);
            merged.raw_flat.extend(c.raw_flat);
            merged.margins.extend(c.margins);
            merged.wins.extend(c.wins);
            merged.round_deltas.extend(c.round_deltas);
            merged.final_bonuses.extend(c.final_bonuses);
        }
        Ok((
            merged.game_ids,
            merged.num_players,
            merged.is_mid_round,
            merged.feat_flat,
            merged.raw_flat,
            merged.margins,
            merged.wins,
            merged.round_deltas,
            merged.final_bonuses,
        ))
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
        margins_abs[p] = terminal_margin(gs, p) as f32;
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
                                for rec in &mut records[round_start..] {
                                    for slot in 0..n {
                                        let p = (rec.curr_player + slot) % n;
                                        rec.rdelta_rot[slot] = (gs.players[p]
                                            .score()
                                            - scores_before[p])
                                            as f32;
                                    }
                                }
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
                                for rec in &mut records[round_start..] {
                                    for slot in 0..n {
                                        let p = (rec.curr_player + slot) % n;
                                        rec.rdelta_rot[slot] = (gs.players[p]
                                            .score()
                                            - scores_before[p])
                                            as f32;
                                    }
                                }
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
    m.add("FEATURE_NAMES", FEATURE_NAMES.to_vec())?;
    m.add("RAW_STATE_DIM", RAW_STATE_DIM)?;
    m.add("ACTION_SPACE", ACTION_SPACE)?;
    m.add_class::<BlauMove>()?;
    m.add_class::<BlauState>()?;
    m.add_class::<BlauAgent>()?;
    m.add_function(wrap_pyfunction!(play_matchups, m)?)?;
    m.add_function(wrap_pyfunction!(collect_paired_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(triaxial_eval_raw, m)?)?;
    m.add_function(wrap_pyfunction!(collect_imitation_data, m)?)?;
    m.add_function(wrap_pyfunction!(play_alphazero_selfplay, m)?)?;
    Ok(())
}
