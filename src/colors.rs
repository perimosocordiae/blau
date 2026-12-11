use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Color {
    Blue = 0,
    Orange,
    Green,
    Red,
    Purple,
    Start,
    Blank,
}

impl Color {
    pub fn is_movable(&self) -> bool {
        *self != Color::Start && *self != Color::Blank
    }
}

#[test]
fn checks_movable() {
    assert!(Color::Blue.is_movable());
    assert!(!Color::Start.is_movable());
    assert!(!Color::Blank.is_movable());
}

pub const ALL_COLORS: [Color; 5] = [
    Color::Blue,
    Color::Orange,
    Color::Green,
    Color::Red,
    Color::Purple,
];

impl TryFrom<usize> for Color {
    type Error = ();
    fn try_from(v: usize) -> Result<Self, Self::Error> {
        ALL_COLORS.get(v).copied().ok_or(())
    }
}
