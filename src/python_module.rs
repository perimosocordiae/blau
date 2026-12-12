use crate::agent::{
    AdversarialSearchAgent, Agent, RoundPlanningAgent, create_agent,
};
use crate::game_state;
use crate::player_move;
use crate::value_model::{
    FEATURE_NAMES, ValueModelSpec, extract_features, terminal_margin,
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
            ga: Arc::from(create_agent(difficulty)),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (
        spec_json,
        num_branches = 6,
        max_depth = 1,
        search_plies = None,
        root_branches = None,
        two_player_plies = None,
        tactical_moves = false,
        direct_eval = false,
        value_order_interior = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_model_json(
        spec_json: &str,
        num_branches: usize,
        max_depth: usize,
        search_plies: Option<usize>,
        root_branches: Option<usize>,
        two_player_plies: Option<usize>,
        tactical_moves: bool,
        direct_eval: bool,
        value_order_interior: bool,
    ) -> PyResult<Self> {
        let spec: ValueModelSpec = serde_json::from_str(spec_json)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let model = spec.build().map_err(PyValueError::new_err)?;
        let ga: Arc<dyn Agent + Send + Sync> = if let Some(plies) = search_plies
        {
            let mut agent =
                AdversarialSearchAgent::new(num_branches, plies, model)
                    .with_tactical_moves(tactical_moves)
                    .with_direct_eval(direct_eval)
                    .with_value_order_interior(value_order_interior);
            if let Some(rb) = root_branches {
                agent = agent.with_root_branches(rb);
            }
            if let Some(tp) = two_player_plies {
                agent = agent.with_two_player_plies(tp);
            }
            Arc::new(agent)
        } else {
            Arc::new(RoundPlanningAgent::with_value_model(
                num_branches,
                max_depth,
                model,
            ))
        };
        Ok(Self { ga })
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

#[pymodule]
fn blau(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__doc__", "Blau's core game logic.")?;
    m.add("FEATURE_NAMES", FEATURE_NAMES.to_vec())?;
    m.add_class::<BlauMove>()?;
    m.add_class::<BlauState>()?;
    m.add_class::<BlauAgent>()?;
    m.add_function(wrap_pyfunction!(play_matchups, m)?)?;
    Ok(())
}
