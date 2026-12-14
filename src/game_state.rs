use crate::colors::{ALL_COLORS, Color};
use crate::player_move::Move;
use crate::player_state::PlayerState;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, Default)]
struct Factory([u8; 5]);

impl Factory {
    fn is_empty(&self) -> bool {
        self.0 == [0; 5]
    }

    fn push(&mut self, color: Color) {
        self.0[color as usize] += 1;
    }

    fn count(&self, color: Color) -> usize {
        self.0[color as usize] as usize
    }

    fn clear(&mut self) {
        self.0 = [0; 5];
    }
}

impl Serialize for Factory {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let len: usize = self.0.iter().map(|&c| c as usize).sum();
        let mut seq = serializer.serialize_seq(Some(len))?;
        for (cidx, &count) in self.0.iter().enumerate() {
            for _ in 0..count {
                seq.serialize_element(&ALL_COLORS[cidx])?;
            }
        }
        seq.end()
    }
}

impl<'de> Deserialize<'de> for Factory {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Self, D::Error> {
        let tiles = Vec::<Color>::deserialize(deserializer)?;
        let mut factory = Factory::default();
        for color in tiles {
            if (color as usize) < 5 {
                factory.push(color);
            }
        }
        Ok(factory)
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Center {
    counts: [u8; 5],
    has_start: bool,
}

impl Center {
    fn new() -> Self {
        Self {
            counts: [0; 5],
            has_start: true,
        }
    }

    fn has_playable_tiles(&self) -> bool {
        self.counts != [0; 5]
    }

    fn get(&self, color: Color) -> usize {
        if color == Color::Start {
            usize::from(self.has_start)
        } else if (color as usize) < 5 {
            self.counts[color as usize] as usize
        } else {
            0
        }
    }

    fn remove_color(&mut self, color: Color) {
        self.counts[color as usize] = 0;
    }

    fn insert_start(&mut self) {
        self.has_start = true;
    }

    fn remove_start(&mut self) -> bool {
        let had = self.has_start;
        self.has_start = false;
        had
    }
}

impl Serialize for Center {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let len = self.counts.iter().filter(|&&c| c > 0).count()
            + usize::from(self.has_start);
        let mut map = serializer.serialize_map(Some(len))?;
        for (cidx, &count) in self.counts.iter().enumerate() {
            if count > 0 {
                map.serialize_entry(&ALL_COLORS[cidx], &(count as usize))?;
            }
        }
        if self.has_start {
            map.serialize_entry(&Color::Start, &1usize)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for Center {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Self, D::Error> {
        let map = HashMap::<Color, usize>::deserialize(deserializer)?;
        let mut center = Center::default();
        for (color, count) in map {
            if color == Color::Start {
                center.has_start = count > 0;
            } else if (color as usize) < 5 {
                center.counts[color as usize] = count as u8;
            }
        }
        Ok(center)
    }
}

/// Total size of the canonical action space: `10 sources (center + 9 sorted
/// factories) × 5 colors × 6 working rows (0..5 + trash)`.
pub const ACTION_SPACE: usize = 10 * 5 * 6;

/// Canonical (factory-sorted) view of the table and public tile pools, along
/// with the mapping from canonical factory slot (`0..num_nonempty`) back to
/// 1-based `Move::factory_idx`.
#[derive(Debug, Clone, Copy)]
pub struct CanonicalTable {
    pub factories: [[u8; 5]; 9],
    pub slot_factory_idx: [usize; 9],
    pub num_nonempty: usize,
    pub center: [u8; 5],
    pub bag: [u8; 5],
    pub lid: [u8; 5],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameState {
    #[serde(skip_deserializing)]
    #[serde(serialize_with = "as_vec_len")]
    tile_bag: Vec<Color>,
    #[serde(skip_deserializing)]
    #[serde(serialize_with = "as_vec_len")]
    box_lid: Vec<Color>,
    factories: Vec<Factory>,
    center: Center,
    pub players: Vec<PlayerState>,
    start_player_idx: usize,
    pub curr_player_idx: usize,
    round_number: usize,
    #[serde(skip, default = "default_rng")]
    rng: ChaCha8Rng,
}

fn default_rng() -> ChaCha8Rng {
    ChaCha8Rng::from_seed([0; 32])
}

fn as_vec_len<S>(vec: &[Color], serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_i64(vec.len() as i64)
}

impl GameState {
    pub fn new(
        player_names: &[&str],
        rng: &mut impl rand::Rng,
    ) -> Result<GameState, String> {
        if player_names.is_empty() {
            return Err("Game requires at least one player.".to_string());
        }
        // Initialize the internal RNG.
        let seed: [u8; 32] = rng.random();
        let mut my_rng = ChaCha8Rng::from_seed(seed);

        let mut tile_bag: Vec<Color> =
            std::iter::repeat_n(ALL_COLORS, 20).flatten().collect();
        tile_bag.shuffle(&mut my_rng);
        let players: Vec<PlayerState> =
            player_names.iter().map(|&p| PlayerState::new(p)).collect();
        let center = Center::new();
        let num_factories = player_names.len() * 2 + 1;
        Ok(GameState {
            tile_bag,
            box_lid: vec![],
            factories: vec![Factory::default(); num_factories],
            center,
            players,
            start_player_idx: my_rng.random_range(0..player_names.len()),
            curr_player_idx: 0,
            round_number: 0,
            rng: my_rng,
        })
    }

    pub fn current_player(&self) -> &PlayerState {
        &self.players[self.curr_player_idx]
    }

    fn current_player_mut(&mut self) -> &mut PlayerState {
        &mut self.players[self.curr_player_idx]
    }

    pub fn is_start_token_available(&self) -> bool {
        self.center.has_start
    }

    pub fn start_player_idx(&self) -> usize {
        self.start_player_idx
    }

    pub fn round_number(&self) -> usize {
        self.round_number
    }

    pub fn remaining_tiles_this_round(&self, color: Color) -> usize {
        let cidx = color as usize;
        let mut count = self.center.counts[cidx] as usize;
        for factory in &self.factories {
            count += factory.0[cidx] as usize;
        }
        count
    }

    pub fn remaining_tiles_by_color(&self) -> [usize; 5] {
        self.table_summary().0
    }

    /// Returns `(total_by_color, center_by_color, non_empty_factories)` in one pass.
    pub fn table_summary(&self) -> ([usize; 5], [usize; 5], usize) {
        let center = self.center.counts.map(usize::from);
        let mut counts = center;
        let mut non_empty = 0usize;
        for factory in &self.factories {
            if !factory.is_empty() {
                non_empty += 1;
                for (total, &n) in counts.iter_mut().zip(&factory.0) {
                    *total += usize::from(n);
                }
            }
        }
        (counts, center, non_empty)
    }

    /// Lossless raw table and public bag/box-lid color counts for neural
    /// raw-state encoders. Non-empty factories are sorted descending
    /// lexicographically so factory ordering is canonical.
    pub fn raw_table_and_bags(
        &self,
    ) -> ([[u8; 5]; 9], [u8; 5], [u8; 5], [u8; 5]) {
        let ct = self.canonical_table_and_bags();
        (ct.factories, ct.center, ct.bag, ct.lid)
    }

    /// Canonical table + bag + box-lid representation plus the exact mapping
    /// from canonical factory slot (`0..num_nonempty`) back to 1-based
    /// `Move::factory_idx` (`1..=9`), keeping policy logits aligned 1-to-1 with
    /// raw state factory slots.
    pub fn canonical_table_and_bags(&self) -> CanonicalTable {
        let mut pairs: [([u8; 5], usize); 9] = [([0; 5], 0); 9];
        let mut num_nonempty = 0usize;
        for (i, f) in self.factories.iter().enumerate() {
            if !f.is_empty() && num_nonempty < 9 {
                pairs[num_nonempty] = (f.0, i + 1);
                num_nonempty += 1;
            }
        }
        pairs[..num_nonempty]
            .sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut factories = [[0u8; 5]; 9];
        let mut slot_factory_idx = [0usize; 9];
        for i in 0..num_nonempty {
            factories[i] = pairs[i].0;
            slot_factory_idx[i] = pairs[i].1;
        }

        let mut bag = [0u8; 5];
        for &c in &self.tile_bag {
            if c.is_movable() {
                bag[c as usize] += 1;
            }
        }
        let mut lid = [0u8; 5];
        for &c in &self.box_lid {
            if c.is_movable() {
                lid[c as usize] += 1;
            }
        }
        CanonicalTable {
            factories,
            slot_factory_idx,
            num_nonempty,
            center: self.center.counts,
            bag,
            lid,
        }
    }

    /// Returns deduplicated legal `(action_id, Move)` pairs in the canonical
    /// `ACTION_SPACE = 300` (`slot * 30 + color * 6 + working_row`) indexing,
    /// where `slot = 0` is center and `slot = 1..=num_nonempty` are canonically
    /// sorted non-empty factories (duplicate factories keep only the first slot).
    pub fn canonical_legal_actions(&self) -> Vec<(usize, Move)> {
        let ct = self.canonical_table_and_bags();
        let player = self.current_player();
        let row_masks: [u8; 5] = ALL_COLORS.map(|c| player.valid_rows_mask(c));
        let mut out = Vec::with_capacity(48);

        // Slot 0: center
        for (cidx, &cnt) in ct.center.iter().enumerate() {
            if cnt > 0 {
                let color = ALL_COLORS[cidx];
                let mut mask = row_masks[cidx];
                while mask != 0 {
                    let row = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    out.push((
                        cidx * 6 + row,
                        Move {
                            color,
                            factory_idx: 0,
                            working_row: row,
                        },
                    ));
                }
            }
        }

        // Slots 1..=num_nonempty: sorted factories (dedup identical adjacent factories)
        for s in 0..ct.num_nonempty {
            if s > 0 && ct.factories[s] == ct.factories[s - 1] {
                continue;
            }
            let slot = s + 1;
            let factory_idx = ct.slot_factory_idx[s];
            for (cidx, &cnt) in ct.factories[s].iter().enumerate() {
                if cnt > 0 {
                    let color = ALL_COLORS[cidx];
                    let mut mask = row_masks[cidx];
                    while mask != 0 {
                        let row = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        out.push((
                            slot * 30 + cidx * 6 + row,
                            Move {
                                color,
                                factory_idx,
                                working_row: row,
                            },
                        ));
                    }
                }
            }
        }
        out
    }

    /// Maps any legal `Move` to its canonical deduplicated `action_id` in `0..300`.
    pub fn move_to_canonical_action(&self, m: &Move) -> Option<usize> {
        let cidx = m.color as usize;
        if cidx >= 5 || m.working_row >= 6 {
            return None;
        }
        let slot = if m.is_from_center() {
            0
        } else {
            let target = self.factories.get(m.factory_idx - 1)?.0;
            let ct = self.canonical_table_and_bags();
            // Always map to the first canonical slot with identical tile counts.
            let pos =
                (0..ct.num_nonempty).find(|&s| ct.factories[s] == target)?;
            pos + 1
        };
        Some(slot * 30 + cidx * 6 + m.working_row)
    }

    fn draw_tile(&mut self) -> Option<Color> {
        if self.tile_bag.is_empty() && !self.box_lid.is_empty() {
            self.tile_bag.append(&mut self.box_lid);
            self.tile_bag.shuffle(&mut self.rng);
        }
        self.tile_bag.pop()
    }

    pub fn start_round(&mut self) {
        self.curr_player_idx = self.start_player_idx;
        // replace the start token in the center
        self.center.insert_start();
        // fill factories from the tile bag
        'fill: for fidx in 0..self.factories.len() {
            for _i in 0..4 {
                if let Some(tile) = self.draw_tile() {
                    self.factories[fidx].push(tile);
                } else {
                    // Both tile bag and box lid are empty.
                    break 'fill;
                }
            }
        }
        self.round_number += 1;
    }

    fn is_round_over(&self) -> bool {
        !self.center.has_playable_tiles()
            && self.factories.iter().all(|f| f.is_empty())
    }

    pub fn num_tiles_taken(&self, m: &Move) -> Result<usize, String> {
        if m.is_from_center() {
            let n = self.center.get(m.color);
            if n > 0 {
                Ok(n)
            } else {
                Err(format!("Color {:?} is not in the center.", m.color))
            }
        } else {
            let factory =
                self.factories.get(m.factory_idx - 1).ok_or_else(|| {
                    format!("Invalid factory #{}.", m.factory_idx)
                })?;
            Ok(factory.count(m.color))
        }
    }

    pub fn take_turn(&mut self, m: &Move) -> Result<bool, String> {
        // println!("player {:?}: {:?}", self.current_player().display_name, m);
        if let Some(err_msg) = m.check_validity() {
            return Err(err_msg);
        }
        let taking_start_token =
            m.is_from_center() && self.is_start_token_available();
        let num_tiles = self.num_tiles_taken(m)?;
        if num_tiles == 0 {
            return Err(format!(
                "Color {:?} is not in factory #{}.",
                m.color, m.factory_idx
            ));
        }
        self.current_player_mut().add_tiles(
            m.working_row,
            m.color,
            num_tiles,
        )?;
        // Now safe to do mutations to game state.
        if m.is_from_center() {
            self.center.remove_color(m.color);
        } else {
            let factory = &mut self.factories[m.factory_idx - 1];
            let taken = m.color as usize;
            for (cidx, &count) in factory.0.iter().enumerate() {
                if cidx != taken {
                    self.center.counts[cidx] += count;
                }
            }
            factory.clear();
        }
        if taking_start_token {
            self.start_player_idx = self.curr_player_idx;
            self.current_player_mut().send_to_trash(Color::Start, 1);
            assert!(self.center.remove_start());
        }
        // Check if the round is over.
        if self.is_round_over() {
            return Ok(true);
        }
        // Set up for the next player.
        self.curr_player_idx += 1;
        self.curr_player_idx %= self.players.len();
        Ok(false)
    }

    pub fn finish_round(&mut self) -> Result<bool, String> {
        if !self.is_round_over() {
            return Err("round isn't over".to_string());
        }
        // Move and score completed working rows.
        for player in &mut self.players {
            for t in player.score_round()? {
                self.box_lid.push(t);
            }
        }
        // Check for the end of the game.
        if self.is_finished() {
            for player in &mut self.players {
                player.score_bonuses();
            }
            return Ok(true);
        }
        Ok(false)
    }

    pub fn is_finished(&self) -> bool {
        self.players.iter().any(|p| p.num_full_rows() > 0)
    }

    pub fn for_each_valid_move_with_count(
        &self,
        mut f: impl FnMut(Move, usize),
    ) {
        self.for_each_valid_move_inner(false, &mut f);
    }

    /// Like [`Self::for_each_valid_move_with_count`], but skips factories
    /// whose tile multiset is identical to an earlier factory (exact symmetry).
    pub fn for_each_unique_valid_move_with_count(
        &self,
        mut f: impl FnMut(Move, usize),
    ) {
        self.for_each_valid_move_inner(true, &mut f);
    }

    fn for_each_valid_move_inner(
        &self,
        dedup_factories: bool,
        f: &mut impl FnMut(Move, usize),
    ) {
        let player = self.current_player();
        let color_masks = ALL_COLORS.map(|c| player.valid_rows_mask(c));
        let mut emit_rows = |factory_idx: usize,
                             color: Color,
                             mut rows: u8,
                             num_tiles: usize| {
            while rows != 0 {
                let working_row = rows.trailing_zeros() as usize;
                rows &= rows - 1;
                f(
                    Move {
                        factory_idx,
                        color,
                        working_row,
                    },
                    num_tiles,
                );
            }
        };
        // Consider all colors from each factory.
        for (fidx, factory) in self.factories.iter().enumerate() {
            if factory.is_empty() {
                continue;
            }
            if dedup_factories
                && self.factories[..fidx]
                    .iter()
                    .any(|prev| prev.0 == factory.0)
            {
                continue;
            }
            for (cidx, &count) in factory.0.iter().enumerate() {
                if count > 0 {
                    emit_rows(
                        fidx + 1,
                        ALL_COLORS[cidx],
                        color_masks[cidx],
                        usize::from(count),
                    );
                }
            }
        }
        // Consider all colors from the center.
        for (cidx, &count) in self.center.counts.iter().enumerate() {
            if count > 0 {
                emit_rows(
                    0,
                    ALL_COLORS[cidx],
                    color_masks[cidx],
                    usize::from(count),
                );
            }
        }
    }

    pub fn valid_moves(&self) -> Vec<Move> {
        let mut result = Vec::with_capacity(64);
        self.for_each_valid_move_with_count(|m, _| result.push(m));
        result
    }

    /// Exact terminal evaluation for a finished game: final score margin against
    /// the best opponent, with a small tiebreak (`±0.5`) on completed horizontal
    /// rows matching Azul's tie-breaking rule.
    pub fn terminal_margin(&self, my_idx: usize) -> f64 {
        let me = &self.players[my_idx];
        let my_score = me.score();
        let best_opp = self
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
    assert_eq!(gs.terminal_margin(0), 0.5);
    assert_eq!(gs.terminal_margin(1), -0.5);
}

#[test]
fn json_roundtrip_factories_and_center() {
    let mut rng = ChaCha8Rng::from_seed([42; 32]);
    let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
    gs.start_round();
    let mv = gs.valid_moves()[0];
    gs.take_turn(&mv).unwrap();
    let json = serde_json::to_string(&gs).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(parsed["factories"].is_array());
    assert!(parsed["center"].is_object());
    let restored: GameState = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.center.counts, gs.center.counts);
    assert_eq!(restored.center.has_start, gs.center.has_start);
    assert_eq!(restored.factories.len(), gs.factories.len());
    for (a, b) in restored.factories.iter().zip(&gs.factories) {
        assert_eq!(a.0, b.0);
    }
}

#[test]
fn round_ends_when_no_tiles_enter_center() {
    let mut rng = ChaCha8Rng::from_seed([1; 32]);
    let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
    // 5 monochromatic factories of 4 tiles each, plus tiles for round 2.
    gs.tile_bag = [
        [Color::Blue; 4],
        [Color::Orange; 4],
        [Color::Green; 4],
        [Color::Red; 4],
        [Color::Purple; 4],
        [Color::Blue; 4],
        [Color::Orange; 4],
        [Color::Green; 4],
        [Color::Red; 4],
        [Color::Purple; 4],
    ]
    .into_iter()
    .flatten()
    .collect();
    gs.start_round();
    let mut round_over = false;
    for fidx in 1..=5 {
        let color = ALL_COLORS
            .into_iter()
            .find(|&c| gs.factories[fidx - 1].count(c) > 0)
            .unwrap();
        round_over = gs
            .take_turn(&Move {
                factory_idx: fidx,
                color,
                working_row: 5,
            })
            .unwrap();
    }
    assert!(
        round_over,
        "round should be over when all factories are empty"
    );
    assert!(!gs.finish_round().unwrap());
    gs.start_round();
    let _ = gs.current_player();
}

#[test]
fn invalid_factory_idx_returns_err() {
    let mut rng = ChaCha8Rng::from_seed([2; 32]);
    let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
    gs.start_round();
    let res = gs.take_turn(&Move {
        factory_idx: 99,
        color: Color::Blue,
        working_row: 0,
    });
    assert!(res.is_err());
}

#[test]
fn start_round_increments_round_number_when_bag_empties() {
    let mut rng = ChaCha8Rng::from_seed([3; 32]);
    let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
    gs.tile_bag.truncate(5);
    gs.start_round();
    assert_eq!(gs.round_number, 1);
}

#[test]
fn start_round_draws_remaining_bag_before_refilling_from_box_lid() {
    let mut rng = ChaCha8Rng::from_seed([0; 32]);
    let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
    gs.center.has_start = false;
    gs.tile_bag = vec![Color::Blue; 4];
    gs.box_lid = vec![Color::Red; 20];
    assert!(!gs.finish_round().unwrap());
    gs.start_round();
    // All 4 tiles remaining in the bag must be drawn before box_lid is used.
    assert_eq!(gs.remaining_tiles_this_round(Color::Blue), 4);
}

#[test]
fn json_omits_rng_state_and_restores_without_rng() {
    let mut rng = ChaCha8Rng::from_seed([4; 32]);
    let mut gs = GameState::new(&["A", "B"], &mut rng).unwrap();
    gs.start_round();
    let json = serde_json::to_string(&gs).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(
        !parsed.as_object().unwrap().contains_key("rng"),
        "serialized GameState should not leak rng state"
    );
    let _restored: GameState = serde_json::from_str(&json).unwrap();
}

#[test]
fn canonical_legal_actions_roundtrip_and_deduplicate() {
    let mut rng = ChaCha8Rng::from_seed([42; 32]);
    let mut gs = GameState::new(&["A", "B", "C", "D"], &mut rng).unwrap();
    gs.start_round();
    // Make two factories identical to verify deduplication.
    gs.factories[1] = gs.factories[0];
    let actions = gs.canonical_legal_actions();
    assert!(!actions.is_empty());
    for &(aid, mv) in &actions {
        assert!(aid < ACTION_SPACE);
        assert_eq!(gs.move_to_canonical_action(&mv), Some(aid));
        let mut ng = gs.clone();
        assert!(ng.take_turn(&mv).is_ok());
    }
    // Every move from the duplicate factory must map to a valid canonical action.
    for mv in gs.valid_moves() {
        let aid = gs.move_to_canonical_action(&mv).unwrap();
        assert!(actions.iter().any(|&(a, _)| a == aid));
    }
}
