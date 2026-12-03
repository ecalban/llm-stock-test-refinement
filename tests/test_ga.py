"""Specification for testgen/ga.py. Make these pass. All tests are deterministic (seeded rng)."""

import random

import pytest

from testgen.ga import Gene, evolve, gaussian_mutate, next_generation, tournament_select, uniform_crossover

PROB = Gene(0.0, 1.0)
WINDOW = Gene(1, 30, integer=True)

# --- Gene.clip ----------------------------------------------------------------------------


@pytest.mark.parametrize(("value", "expected"), [(1.7, 1.0), (-0.2, 0.0), (0.4, 0.4), (0.0, 0.0)])
def test_clip_float_gene(value, expected):
    assert PROB.clip(value) == expected


@pytest.mark.parametrize(("value", "expected"), [(4.6, 5), (4.4, 4), (0.2, 1), (99, 30)])
def test_clip_integer_gene_rounds_then_clips(value, expected):
    result = WINDOW.clip(value)
    assert result == expected
    assert isinstance(result, int)


# --- tournament_select --------------------------------------------------------------------

POP = [[0.1], [0.2], [0.3], [0.4]]
FIT = [1.0, 4.0, 2.0, 3.0]


def test_tournament_returns_member_of_population():
    chosen = tournament_select(POP, FIT, k=2, rng=random.Random(1))
    assert any(chosen is ind for ind in POP)


def test_big_tournament_almost_always_finds_the_best():
    rng = random.Random(2)
    wins = sum(tournament_select(POP, FIT, k=20, rng=rng) is POP[1] for _ in range(200))
    assert wins >= 195


def test_tournament_of_one_is_random_selection():
    rng = random.Random(3)
    picked = {id(tournament_select(POP, FIT, k=1, rng=rng)) for _ in range(200)}
    assert len(picked) == 4  # every individual gets picked at some point


def test_larger_k_means_more_selection_pressure():
    def share_of_best(k):
        rng = random.Random(4)
        return sum(tournament_select(POP, FIT, k=k, rng=rng) is POP[1] for _ in range(1000)) / 1000

    assert share_of_best(1) < share_of_best(2) < share_of_best(3)


# --- uniform_crossover --------------------------------------------------------------------


def test_crossover_children_are_mirror_images():
    a, b = [0.0] * 8, [1.0] * 8
    c1, c2 = uniform_crossover(a, b, random.Random(5))
    assert [x + y for x, y in zip(c1, c2)] == [1.0] * 8  # every position: one from a, one from b
    assert 0 < sum(c1) < 8  # actually mixed
    assert a == [0.0] * 8 and b == [1.0] * 8  # parents untouched


def test_crossover_with_p_one_copies_parents():
    a, b = [0.1, 0.2], [0.9, 0.8]
    c1, c2 = uniform_crossover(a, b, random.Random(6), p=1.0)
    assert (c1, c2) == (a, b)
    assert c1 is not a and c2 is not b


# --- gaussian_mutate ----------------------------------------------------------------------


def test_mutation_rate_zero_changes_nothing():
    ind = [0.3, 10]
    out = gaussian_mutate(ind, [PROB, WINDOW], random.Random(7), rate=0.0)
    assert out == ind and out is not ind


def test_mutation_rate_one_moves_every_gene_and_respects_bounds():
    rng = random.Random(8)
    ind = [0.5, 15]
    for _ in range(200):
        out = gaussian_mutate(ind, [PROB, WINDOW], rng, rate=1.0, sigma=0.5)
        assert 0.0 <= out[0] <= 1.0
        assert 1 <= out[1] <= 30 and isinstance(out[1], int)
    assert ind == [0.5, 15]


def test_mutation_step_is_relative_to_gene_range():
    rng = random.Random(9)
    small = [abs(gaussian_mutate([0.5], [PROB], rng, rate=1.0, sigma=0.05)[0] - 0.5) for _ in range(300)]
    wide = Gene(0, 1000)
    big = [abs(gaussian_mutate([500], [wide], rng, rate=1.0, sigma=0.05)[0] - 500) for _ in range(300)]
    assert sum(small) / 300 < 0.1  # about 0.04 on a [0, 1] gene
    assert sum(big) / 300 > 10  # about 40 on a [0, 1000] gene


# --- next_generation ----------------------------------------------------------------------


def test_next_generation_keeps_size_and_bounds():
    rng = random.Random(10)
    pop = [[rng.random(), rng.randint(1, 30)] for _ in range(7)]
    fit = [rng.random() for _ in pop]
    new = next_generation(pop, fit, [PROB, WINDOW], rng)
    assert len(new) == 7
    assert all(0 <= p <= 1 and 1 <= w <= 30 for p, w in new)


def test_elitism_keeps_the_best_unchanged_at_the_front():
    pop = [[0.1], [0.9], [0.5], [0.3]]
    fit = [1.0, 9.0, 5.0, 3.0]
    new = next_generation(pop, fit, [PROB], random.Random(11), elite=2, mutation_rate=1.0)
    assert new[0] == [0.9] and new[1] == [0.5]
    assert new[0] is not pop[1]  # a copy, not the same list


def test_no_crossover_and_no_mutation_only_copies_parents():
    pop = [[0.1, 1], [0.2, 2], [0.3, 3]]
    fit = [1.0, 2.0, 3.0]
    new = next_generation(pop, fit, [PROB, WINDOW], random.Random(12),
                          elite=0, crossover_rate=0.0, mutation_rate=0.0)
    assert all(ind in pop for ind in new)


# --- evolve (given) on the hand example -------------------------------------------------------


def test_evolve_finds_the_boundary_of_the_hand_example():
    # The worked example from the report: kill `p >= 0.55` -> `p > 0.55`, i.e. find p = 0.55.
    gene = Gene(0, 100, integer=True)
    result = evolve(lambda ind: 100 - abs(ind[0] - 55), [[40], [70], [52], [19]], [gene],
                    generations=50, rng=random.Random(13), target=100)
    assert result.best == [55]
    assert result.best_fitness == 100
    assert result.history == sorted(result.history)  # elitism: best never gets worse
