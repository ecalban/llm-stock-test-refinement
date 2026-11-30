"""Step 6 of the test layer: a small genetic algorithm for test inputs.

The LLM writes tests but often guesses the wrong expected value, and it rarely hits
boundary values (0.55 exactly, a window equal to the list length). A GA is good at
exactly that: it searches the INPUT space, and the expected value comes from running
the original code, so there is no oracle guess at all.

This file holds only the generic GA: individuals are lists of numbers, each number
(a "gene") has bounds. Which function is called with those numbers and how many
mutants an input kills is the fitness function, supplied from outside (next step).

Design (see the interim report, section 7):
    selection   tournament, k = 3          (Eiben & Smith 2015, section 5.2.4)
    crossover   uniform, p = 0.5           (section 4.2)
    mutation    Gaussian, clipped to bounds (section 4.4) -> no Hamming cliff
    survivors   generational + elitism     (section 5.3)

All randomness goes through an explicit `rng` (random.Random), so a run with the same
seed is repeatable and the tests are deterministic.

tests/test_ga.py describes what each function must do. Fill in the TODOs in this order:
Gene.clip -> tournament_select -> uniform_crossover -> gaussian_mutate -> next_generation.
evolve() is given.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from operator import index

Individual = list[float]


@dataclass(frozen=True)
class Gene:
    """Allowed range of one number in an individual."""

    lo: float
    hi: float
    integer: bool = False  # e.g. a window length must stay a whole number

    def clip(self, value: float) -> float:
        if self.integer:
            value = round(value)

        if value < self.lo:
            value = self.lo
        elif value > self.hi:
            value = self.hi

        if self.integer:
            return int(value)
        return float(value)



def tournament_select(
    population: Sequence[Individual], fitness: Sequence[float], k: int, rng: random.Random
) -> Individual:
    best_i = None
    for _ in range(k):
        ran_ind = rng.randrange(len(population))

        if best_i is None or fitness[ran_ind] > fitness[best_i]:
            best_i = ran_ind

    return population[best_i]


def uniform_crossover(
    a: Individual, b: Individual, rng: random.Random, p: float = 0.5
) -> tuple[Individual, Individual]:

    c1 = []
    c2 = []
    for ga, gb in zip(a, b):
        r = rng.random()
        if r < p:
            c1.append(ga)
            c2.append(gb)
        else:
            c1.append(gb)
            c2.append(ga)

    return c1, c2



def gaussian_mutate(
    individual: Individual,
    genes: Sequence[Gene],
    rng: random.Random,
    rate: float,
    sigma: float = 0.1,
) -> Individual:
    """Return a NEW individual. For every position draw r = rng.random(): if r < rate,
    add Gaussian noise rng.gauss(0, sigma * (gene.hi - gene.lo)) to the value;
    always pass the result through gene.clip(). The step size is relative to the gene's
    range, so a probability in [0, 1] and a window in [2, 60] are both moved sensibly.
    """
    out = []
    for v, gene in zip(individual, genes):
        r = rng.random()
        if r < rate:
            noise = rng.gauss(0, sigma * (gene.hi - gene.lo))
            v += noise

        out.append(gene.clip(v))
    return out


def next_generation(
    population: Sequence[Individual],
    fitness: Sequence[float],
    genes: Sequence[Gene],
    rng: random.Random,
    *,
    elite: int = 1,
    k: int = 3,
    crossover_rate: float = 0.7,
    mutation_rate: float | None = None,
) -> list[Individual]:
    if mutation_rate is None:
        mutation_rate = 1 / len(genes)

    new = []  # elitism
    order = sorted(range(len(population)), key=lambda i: fitness[i], reverse=True)  # fix 1
    for i in order[:elite]:
        new.append(list(population[i]))  # fix 2: a copy, not the same list

    while len(new) < len(population):  # fill the rest
        pa = tournament_select(population, fitness, k, rng)
        pb = tournament_select(population, fitness, k, rng)
        if rng.random() < crossover_rate:
            c1, c2 = uniform_crossover(pa, pb, rng)
        else:
            c1, c2 = list(pa), list(pb)  # fix 3
        c1 = gaussian_mutate(c1, genes, rng, mutation_rate)  # fix 4
        c2 = gaussian_mutate(c2, genes, rng, mutation_rate)  # fix 4
        new.append(c1)
        if len(new) < len(population):  # fix 5: room for one more?
            new.append(c2)

    return new


@dataclass
class EvolutionResult:
    best: Individual
    best_fitness: float
    history: list[float] = field(default_factory=list)  # best fitness per generation
    evaluations: int = 0


def evolve(
    fitness_fn: Callable[[Individual], float],
    initial: Sequence[Individual],
    genes: Sequence[Gene],
    *,
    generations: int = 30,
    rng: random.Random | None = None,
    target: float | None = None,
    **operators,
) -> EvolutionResult:
    """Given. Runs the GA; stops early when the best fitness reaches `target`."""
    rng = rng or random.Random(0)
    population = [[g.clip(v) for g, v in zip(genes, ind)] for ind in initial]
    result = EvolutionResult(best=list(population[0]), best_fitness=float("-inf"))
    for _ in range(generations + 1):
        fitness = [fitness_fn(ind) for ind in population]
        result.evaluations += len(population)
        best_index = max(range(len(population)), key=fitness.__getitem__)
        if fitness[best_index] > result.best_fitness:
            result.best, result.best_fitness = list(population[best_index]), fitness[best_index]
        result.history.append(result.best_fitness)
        if target is not None and result.best_fitness >= target:
            break
        population = next_generation(population, fitness, genes, rng, **operators)
    return result
