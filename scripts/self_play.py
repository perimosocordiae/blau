#!/usr/bin/env python3
from argparse import ArgumentParser
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st

from blau import BlauAgent, BlauState


def main():
    ap = ArgumentParser()
    ap.add_argument("--num_players", type=int, default=4)
    ap.add_argument("--num_games", type=int, default=100)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--base_level", type=int, default=1)
    ap.add_argument("--test_level", type=int, default=2)
    ap.add_argument("--base_model", type=Path, default=None)
    ap.add_argument("--test_model", type=Path, default=None)
    ap.add_argument("--num_branches", type=int, default=6)
    ap.add_argument("--max_depth", type=int, default=1)
    ap.add_argument("--base_search_plies", type=int, default=None)
    ap.add_argument("--test_search_plies", type=int, default=None)
    ap.add_argument("--root_branches", type=int, default=None)
    ap.add_argument("--two_player_plies", type=int, default=None)
    ap.add_argument("--tactical_moves", action="store_true")
    ap.add_argument("--test_direct_eval", action="store_true")
    ap.add_argument("--test_value_order_interior", action="store_true")
    args = ap.parse_args()

    def make_agent(
        level: int,
        model_path: Path | None,
        search_plies: int | None,
        direct_eval: bool = False,
        value_order_interior: bool = False,
    ) -> BlauAgent:
        if model_path is not None:
            return BlauAgent.from_model_json(
                model_path.read_text(),
                num_branches=args.num_branches,
                max_depth=args.max_depth,
                search_plies=search_plies,
                root_branches=args.root_branches,
                two_player_plies=args.two_player_plies,
                tactical_moves=args.tactical_moves,
                direct_eval=direct_eval,
                value_order_interior=value_order_interior,
            )
        return BlauAgent(level)

    agents = [
        make_agent(
            args.test_level,
            args.test_model,
            args.test_search_plies,
            direct_eval=args.test_direct_eval,
            value_order_interior=args.test_value_order_interior,
        )
    ] + [
        make_agent(args.base_level, args.base_model, args.base_search_plies)
        for _ in range(args.num_players - 1)
    ]
    agent_names = ["Test", "B", "C", "D"][: args.num_players]

    scores = play_games(agents, agent_names, args.num_games)
    print("Per game scoring")
    print(scores.describe())
    if args.plot:
        _, axes = plt.subplots(ncols=3, figsize=(15, 5))
        axes[0].violinplot(scores, showextrema=False, widths=0.8)
        scores.plot(kind="box", ax=axes[0], xlabel="AI Player", ylabel="Score")
        axes[0].set_xlabel("AI Player")

    # compute rankings (1 = winner; ties share the better rank)
    ranks = scores.rank(axis=1, ascending=False, method="min").astype(int)
    print("\nPer game ranking (1 = winner)")
    print(ranks.describe())
    if args.plot:
        expected = args.num_games // args.num_players
        n = args.num_players + 1
        hist = pd.DataFrame(
            {
                name: np.bincount(ranks[name], minlength=n)[1:] - expected
                for name in agent_names
            },
            index=np.arange(1, n),
        )
        axes[1].axhline(expected, c="k", ls="--")
        hist.plot(
            kind="bar",
            ax=axes[1],
            legend=True,
            xlabel="Rank",
            ylabel="Frequency",
            bottom=expected,
        )

    # compute p-values for test outperforming the others
    p_values = np.array(
        [
            st.wilcoxon(
                scores.Test - scores[name],
                zero_method="pratt",
                alternative="greater",
                mode="approx",
            ).pvalue
            for name in agent_names[1:]
        ], dtype=float
    )
    print("\np-Values:", p_values)
    if (p_values < 0.05).all():
        print("Test condition is an improvement!")
    elif (p_values > 0.95).all():
        print("Test condition is a regression!")
    else:
        print("Test condition is inconclusive.")

    # compute running Elo ratings
    k = 20
    elos = np.zeros((len(scores) + 1, args.num_players))
    elos[0] = 1500 + np.arange(args.num_players)
    for i, s in enumerate(scores.values):
        elos[i + 1] = elos[i] + update_elos(elos[i], s, k)
        k = max(0.99 * k, 1)
    print("\nFinal Elo ratings:")
    for elo, name in sorted(zip(elos[-1], agent_names), reverse=True):
        print(f"{name}: {elo:.2f}")
    if args.plot:
        lines = axes[2].plot(elos)
        axes[2].legend(lines, agent_names)
        axes[2].set_xlabel("Games Played")
        axes[2].set_ylabel("Elo rating")
        plt.tight_layout()
        plt.show()

    if args.debug:
        import IPython

        IPython.embed()


def play_games(
    agents: list[BlauAgent], agent_names: list[str], num_games: int
) -> pd.DataFrame:
    agent_scores: dict[str, list[int]] = {n: [] for n in agent_names}
    for _ in range(num_games):
        game = BlauState(agent_names)
        while True:
            game.start_round()
            while True:
                ai = agents[game.curr_player_idx]
                move = ai.choose_action(game)
                if game.do_move(move):
                    break
            if game.finish_round():
                break
        for name, score in game.players():
            agent_scores[name].append(score)
    return pd.DataFrame(agent_scores)


def _elo_expected(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400))


def update_elos(
    current_elos: Sequence[float], game_scores: Sequence[float], elo_k: float
) -> list[float]:
    num_players = len(current_elos)
    elo_change = [0.0] * num_players
    if num_players < 2:
        return elo_change
    k_pair = elo_k / (num_players - 1)
    for i in range(num_players):
        for j in range(i + 1, num_players):
            expected_i = _elo_expected(current_elos[i], current_elos[j])
            if game_scores[i] > game_scores[j]:
                actual_i = 1.0
            elif game_scores[i] < game_scores[j]:
                actual_i = 0.0
            else:
                actual_i = 0.5
            delta = k_pair * (actual_i - expected_i)
            elo_change[i] += delta
            elo_change[j] -= delta
    return elo_change


if __name__ == "__main__":
    main()
