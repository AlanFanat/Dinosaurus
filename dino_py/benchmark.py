

import argparse
import contextlib
import csv
import io
import os
import random
import statistics

os.environ["SDL_VIDEODRIVER"] = "dummy"  # окно не нужно

import pygame

from dino_py import main as game
from dino_py import state
from dino_py.player import Player
from dino_py.population import Population

MAX_FRAMES = 30000  # предел одного забега: 10000 очков


def new_world():
    game.reset_obstacles()
    state.grounds = []


def train(seed, generations, size, writer, name):
    """Обучает популяцию и возвращает мозг лучшего динозавра за всё обучение."""
    random.seed(seed)
    state.next_connection_no = 1000
    new_world()
    state.pop = pop = Population(size)
    best_score, best_brain = -1, None

    for gen in range(1, generations + 1):
        while not pop.done() and pop.population_life < MAX_FRAMES:
            game.update_obstacles(None)
            pop.update_alive()

        scores = [p.score for p in pop.pop]
        champion = max(pop.pop, key=lambda p: p.score)
        if champion.score > best_score:
            best_score, best_brain = champion.score, champion.brain.clone()

        writer.writerow([name, seed, gen, max(scores),
                         round(statistics.mean(scores), 1), statistics.median(scores)])
        print(f"запуск {seed}, поколение {gen}: лучший {max(scores)}", flush=True)

        for p in pop.pop:
            p.dead = True
        with contextlib.redirect_stdout(io.StringIO()):  # без лишнего вывода
            pop.natural_selection()
        new_world()

    return best_brain


def test(brain, course):
    """Один забег без мутаций. Одинаковый course даёт одинаковую трассу."""
    random.seed(10_000 + course)
    new_world()
    state.pop.population_life = 0
    player = Player()
    player.brain = brain.clone()
    player.brain.generate_network()

    while not player.dead and state.pop.population_life < MAX_FRAMES:
        game.update_obstacles(None)
        state.pop.population_life += 1
        player.look()
        player.think()
        player.update()
    return player.score


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="название версии")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--gens", type=int, default=30)
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--tests", type=int, default=100)
    args = parser.parse_args()

    pygame.init()
    pygame.display.set_mode((1, 1))
    state.show_nothing = True
    game.load_sprites()

    all_scores = []
    with open(f"train_{args.name}.csv", "w", newline="") as f_train, \
         open(f"test_{args.name}.csv", "w", newline="") as f_test:
        train_csv, test_csv = csv.writer(f_train), csv.writer(f_test)
        train_csv.writerow(["version", "run", "generation", "best", "mean", "median"])
        test_csv.writerow(["version", "run", "course", "score"])

        for seed in range(args.runs):
            brain = train(seed, args.gens, args.size, train_csv, args.name)
            for course in range(args.tests):
                score = test(brain, course)
                test_csv.writerow([args.name, seed, course, score])
                all_scores.append(score)
            f_train.flush()
            f_test.flush()

    print(f"\n{args.name}: средний {statistics.mean(all_scores):.1f}, "
          f"медиана {statistics.median(all_scores)}, лучший {max(all_scores)}")


if __name__ == "__main__":
    run()