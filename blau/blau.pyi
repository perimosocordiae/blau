FEATURE_NAMES: list[str]
RAW_STATE_DIM: int
ACTION_SPACE: int


class BlauMove:
    @property
    def factory_idx(self) -> int: ...
    @property
    def color(self) -> int: ...
    @property
    def working_row(self) -> int: ...
    def __init__(
        self, factory_idx: int, cidx: int, working_row: int
    ) -> None: ...


class BlauState:
    @property
    def curr_player_idx(self) -> int: ...
    def __init__(self, names: list[str]) -> None: ...
    def do_move(self, m: BlauMove) -> bool: ...
    def finish_round(self) -> bool: ...
    def start_round(self) -> None: ...
    def to_json(self) -> str: ...
    def players(self) -> list[tuple[str, int]]: ...
    def is_finished(self) -> bool: ...
    def features(self, player_idx: int) -> list[float]: ...
    def terminal_margin(self, player_idx: int) -> float: ...


class BlauAgent:
    def __init__(self, difficulty: int) -> None: ...
    @staticmethod
    def from_model_json(
        spec_json: str,
        num_branches: int = 4,
        search_plies: int = 3,
        root_branches: int | None = None,
        two_player_plies: int | None = None,
        tactical_moves: bool = False,
        value_order_interior: bool = False,
    ) -> "BlauAgent": ...
    @staticmethod
    def from_triaxial_json(
        spec_json: str,
        num_sims: int = 64,
        c_puct: float = 1.25,
    ) -> "BlauAgent": ...
    def choose_action(self, game: BlauState) -> BlauMove: ...


def play_matchups(
    matchups: list[list[BlauAgent]],
    collect_features: bool = False,
    num_threads: int | None = None,
    collect_mid_round: bool = False,
) -> tuple[list[list[int]], list[list[float]], list[list[float]], list[float]]: ...


def collect_paired_dataset(
    matchups: list[list[BlauAgent]],
    num_threads: int | None = None,
) -> tuple[
    list[int],
    list[int],
    list[int],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]: ...


def triaxial_eval_raw(
    spec_json: str,
    raw_flat: list[float],
) -> tuple[list[float], list[float], list[float]]: ...


def collect_imitation_data(
    matchups: list[list[BlauAgent]],
    num_threads: int | None = None,
) -> tuple[
    bytes,
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]: ...


def play_alphazero_selfplay(
    spec_json: str,
    num_games: int,
    num_sims: int = 48,
    gumbel_max_actions: int = 12,
    c_puct: float = 1.25,
    num_threads: int | None = None,
) -> tuple[
    bytes,
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]: ...
