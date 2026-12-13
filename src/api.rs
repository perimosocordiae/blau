use std::ops::RangeInclusive;

use blau_api::{GameAPI, PlayerInfo, Result, ranks_from_keys};
use serde::{Deserialize, Serialize};

use crate::{
    agent::{Agent, NUM_AGENT_TIERS, create_agent, create_agent_by_index},
    game_state::GameState,
    player_move,
};

/// Parameters for game initialization.
#[derive(Deserialize)]
struct GameParams {
    tutor_mode: bool,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct MoveMessage {
    color: usize,
    factory: usize,
    working: usize,
}

impl MoveMessage {
    pub fn to_move(&self) -> Result<player_move::Move> {
        let color = self.color.try_into().map_err(|_| "Invalid color")?;
        Ok(player_move::Move {
            color,
            factory_idx: self.factory,
            working_row: self.working,
        })
    }
    pub fn from_move(mv: &player_move::Move) -> Self {
        Self {
            color: mv.color as usize,
            factory: mv.factory_idx,
            working: mv.working_row,
        }
    }
}

#[derive(Serialize)]
struct TakeTurnMessage<'a> {
    #[serde(flatten)]
    move_: &'a MoveMessage,
    player_idx: usize,
    round_over: bool,
    winner: Option<&'a str>,
    game_data: &'a GameState,
}

#[derive(Serialize)]
#[serde(tag = "action")]
#[serde(rename_all = "lowercase")]
enum GameMessage<'a> {
    Start { game_id: i64 },
    Tutor(MoveMessage),
    Play(TakeTurnMessage<'a>),
    End(TakeTurnMessage<'a>),
}

pub struct BlauAPI {
    // Current game state
    state: GameState,
    // Player IDs in the same order as agents
    player_ids: Vec<String>,
    // None if human player
    agents: Vec<Option<Box<dyn Agent + Send + Sync>>>,
    // Indicates if the game is over
    game_over: bool,
    // Optional tutor agent for hinting human moves
    tutor: Option<Box<dyn Agent + Send + Sync>>,
}

impl BlauAPI {
    fn do_action(
        &mut self,
        action: &MoveMessage,
        notice_cb: &mut dyn FnMut(&str, &str),
    ) -> Result<()> {
        let player_idx = self.state.curr_player_idx;
        let round_over = self.state.take_turn(&action.to_move()?)?;
        let mut winner = None;
        if round_over {
            self.game_over = self.state.finish_round()?;
            if self.game_over {
                let max_idx = self
                    .state
                    .players
                    .iter()
                    .enumerate()
                    .max_by_key(|&(_idx, p)| (p.score(), p.num_full_rows()))
                    .map(|(idx, _p)| idx)
                    .ok_or("No players to determine winner")?;
                winner = Some(self.player_ids[max_idx].as_str());
            } else {
                self.state.start_round();
            }
        }
        // Notify all human players of the action.
        let turn_msg = TakeTurnMessage {
            move_: action,
            player_idx,
            round_over,
            winner,
            game_data: &self.state,
        };
        let msg = if self.game_over {
            GameMessage::End(turn_msg)
        } else {
            GameMessage::Play(turn_msg)
        };
        let msg = serde_json::to_string(&msg)?;
        for idx in self.human_player_idxs() {
            notice_cb(self.player_ids[idx].as_str(), &msg);
        }
        Ok(())
    }
    fn human_player_idxs(&self) -> impl Iterator<Item = usize> + '_ {
        self.agents.iter().enumerate().filter_map(|(idx, agent)| {
            if agent.is_none() { Some(idx) } else { None }
        })
    }
    fn process_agents(
        &mut self,
        notice_cb: &mut dyn FnMut(&str, &str),
    ) -> Result<()> {
        while !self.game_over {
            if let Some(ai) = &self.agents[self.state.curr_player_idx] {
                let mv = ai.choose_action(&self.state);
                self.do_action(&MoveMessage::from_move(&mv), notice_cb)?;
            } else if let Some(tutor) = &self.tutor {
                let tutor_mv = tutor.choose_action(&self.state);
                // Send tutor move to human player.
                let msg = GameMessage::Tutor(MoveMessage::from_move(&tutor_mv));
                let msg = serde_json::to_string(&msg)?;
                notice_cb(self.current_player_id(), &msg);
                break;
            } else {
                // Next player is human.
                break;
            }
        }
        Ok(())
    }
}
impl GameAPI for BlauAPI {
    fn player_count_range() -> RangeInclusive<usize> {
        2..=4
    }

    fn init(players: &[PlayerInfo], params: Option<&str>) -> Result<Self> {
        let params: GameParams = match params {
            Some(p) => serde_json::from_str(p)?,
            None => GameParams { tutor_mode: false },
        };
        let mut rng = rand::rng();
        let player_names: Vec<&str> =
            players.iter().map(|p| p.id.as_str()).collect();
        let state = GameState::new(&player_names, &mut rng)?;
        let player_ids = players.iter().map(|p| p.id.clone()).collect();
        let agents =
            players.iter().map(|p| p.level.map(create_agent)).collect();
        let tutor = params
            .tutor_mode
            .then(|| create_agent_by_index(NUM_AGENT_TIERS - 1));
        Ok(Self {
            state,
            player_ids,
            agents,
            game_over: false,
            tutor,
        })
    }

    fn restore(player_ids: &[String], final_state: &str) -> Result<Self> {
        let fs: GameState = serde_json::from_str(final_state)?;
        Ok(Self {
            state: fs,
            player_ids: player_ids.to_vec(),
            agents: vec![], // No agents in restored game.
            game_over: true,
            tutor: None, // Tutor games are not stored.
        })
    }

    fn start(
        &mut self,
        game_id: i64,
        notice_cb: &mut dyn FnMut(&str, &str),
    ) -> Result<()> {
        self.state.start_round();
        let msg = GameMessage::Start { game_id };
        let msg = serde_json::to_string(&msg)?;
        for idx in self.human_player_idxs() {
            notice_cb(self.player_ids[idx].as_str(), &msg);
        }
        // Advance to wait for the next player action.
        self.process_agents(notice_cb)?;
        Ok(())
    }

    fn process_action(
        &mut self,
        action: &str,
        notice_cb: &mut dyn FnMut(&str, &str),
    ) -> Result<()> {
        if self.game_over {
            return Err("Game is over".into());
        }
        let action: MoveMessage = serde_json::from_str(action)?;
        self.do_action(&action, notice_cb)?;
        // Advance to wait for the next player action.
        self.process_agents(notice_cb)?;
        Ok(())
    }

    fn is_game_over(&self) -> bool {
        self.game_over
    }

    fn final_state(&self) -> Result<String> {
        if !self.game_over {
            return Err("Game is not finished".into());
        }
        Ok(serde_json::to_string(&self.state)?)
    }

    fn player_view(&self, _player_id: &str) -> Result<String> {
        Ok(serde_json::to_string(&self.state)?)
    }

    fn current_player_id(&self) -> &str {
        self.player_ids[self.state.curr_player_idx].as_str()
    }

    fn player_scores(&self) -> Vec<i32> {
        self.state.players.iter().map(|p| p.score()).collect()
    }

    fn player_ranks(&self) -> Vec<usize> {
        let keys: Vec<(i32, i32)> = self
            .state
            .players
            .iter()
            .map(|p| (p.score(), p.num_full_rows()))
            .collect();
        ranks_from_keys(&keys)
    }

    fn should_persist(&self) -> bool {
        self.tutor.is_none()
    }
}

#[test]
fn exercise_api() {
    assert_eq!(BlauAPI::player_count_range(), 2..=4);
    let players = vec![
        PlayerInfo::human("foo"),
        PlayerInfo::ai("bot", 1, (NUM_AGENT_TIERS - 1) as u8),
    ];
    let mut game: BlauAPI =
        GameAPI::init(&players, Some(r#"{"tutor_mode": true}"#)).unwrap();
    assert!(!game.should_persist());

    let mut num_notices = 0;
    game.start(1234, &mut |id, msg| {
        assert_eq!(id, "foo");
        match num_notices {
            // First notice is the start message.
            0 => {
                assert_eq!(msg, r#"{"action":"start","game_id":1234}"#);
            }
            // Any others are tutor or bot moves.
            1..=2 => {
                assert!(
                    msg.starts_with(r#"{"action":"#),
                    "notice={num_notices} msg={msg}"
                );
            }
            _ => panic!("Too many notices: {num_notices}"),
        }
        num_notices += 1;
    })
    .unwrap();

    let view_json = game.player_view("foo").unwrap();
    assert!(view_json.starts_with("{"));

    num_notices = 0;
    let mv = game.state.valid_moves()[0];
    game.process_action(
        &serde_json::to_string(&MoveMessage::from_move(&mv)).unwrap(),
        &mut |id, msg| {
            assert_eq!(id, "foo");
            assert!(msg.starts_with("{"));
            num_notices += 1;
        },
    )
    .unwrap();
    // One for us, one for the bot move, one for the tutor.
    assert_eq!(num_notices, 3);
}

#[test]
fn init_rejects_empty_players() {
    assert!(BlauAPI::init(&[], None).is_err());
}

#[test]
fn winner_tie_breaks_by_full_rows() {
    use crate::colors::Color;

    let players = vec![PlayerInfo::human("alice"), PlayerInfo::human("bob")];
    let mut game = BlauAPI::init(&players, None).unwrap();
    // Set up end of final round: only 1 tile left (in factory 1) to play.
    game.state.curr_player_idx = 1; // bob's turn to take the final tile
    // alice (idx 0): 4 tiles in row 0 + completed working row 0 -> 5 + 2 row bonus = 7 pts, 1 full row.
    game.state.players[0].played_tiles[0] = [true, true, true, true, false];
    game.state.players[0].working_count[0] = 1;
    game.state.players[0].working_color[0] = Color::Purple; // col 4
    // bob (idx 1): full col 0 (0 full rows) -> 7 col bonus = 7 pts, 0 full rows.
    for row in &mut game.state.players[1].played_tiles {
        row[0] = true;
    }
    // Put a single move remaining in the center (via restore JSON with only 1 Red tile in center).
    let mut val: serde_json::Value = serde_json::to_value(&game.state).unwrap();
    val["center"] = serde_json::json!({"Red": 1});
    game.state = serde_json::from_value(val).unwrap();

    let mut end_msg = String::new();
    let mv = MoveMessage {
        color: Color::Red as usize,
        factory: 0,
        working: 5, // trash -> -1 clamped to 0, + 7 col bonus = 7
    };
    game.process_action(
        &serde_json::to_string(&mv).unwrap(),
        &mut |id, msg| {
            if id == "alice" {
                end_msg = msg.to_string();
            }
        },
    )
    .unwrap();
    assert!(game.is_game_over());
    assert_eq!(game.player_scores(), vec![7, 7]);
    assert_eq!(game.player_ranks(), vec![1, 2]);
    let parsed: serde_json::Value = serde_json::from_str(&end_msg).unwrap();
    assert_eq!(parsed["winner"], "alice");

    // Verify restore works with player_ids: &[String] and preserves ranks.
    let saved = game.final_state().unwrap();
    let restored =
        BlauAPI::restore(&["alice".to_string(), "bob".to_string()], &saved)
            .unwrap();
    assert!(restored.is_game_over());
    assert_eq!(restored.player_scores(), vec![7, 7]);
    assert_eq!(restored.player_ranks(), vec![1, 2]);
}
