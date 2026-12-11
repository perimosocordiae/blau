use crate::agent::{Agent, RoundPlanningAgent, create_agent};
use crate::game_state;
use crate::player_move;
use crate::value_model::{
    FEATURE_NAMES, ValueModelSpec, extract_features, terminal_margin,
};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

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
    ga: Box<dyn Agent + Send + Sync>,
}

#[pymethods]
impl BlauAgent {
    #[new]
    fn new(difficulty: usize) -> Self {
        Self {
            ga: create_agent(difficulty),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (spec_json, num_branches = 6, max_depth = 1))]
    fn from_model_json(
        spec_json: &str,
        num_branches: usize,
        max_depth: usize,
    ) -> PyResult<Self> {
        let spec: ValueModelSpec = serde_json::from_str(spec_json)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let model = spec.build().map_err(PyValueError::new_err)?;
        Ok(Self {
            ga: Box::new(RoundPlanningAgent::with_value_model(
                num_branches,
                max_depth,
                model,
            )),
        })
    }

    fn choose_action(&self, game: PyRef<'_, BlauState>) -> BlauMove {
        BlauMove {
            pm: self.ga.choose_action(&game.gs),
        }
    }
}

#[pymodule]
fn blau(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__doc__", "Blau's core game logic.")?;
    m.add("FEATURE_NAMES", FEATURE_NAMES.to_vec())?;
    m.add_class::<BlauMove>()?;
    m.add_class::<BlauState>()?;
    m.add_class::<BlauAgent>()?;
    Ok(())
}
