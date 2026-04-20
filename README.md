<div align="center">

# Introduction to Artificial Intelligence

**Pacman search agents · Propositional logic planning · CSP · Game trees**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![UC Berkeley](https://img.shields.io/badge/Based_on-UC_Berkeley_CS188-blue)

*Course projects and exercises — Introduction to AI · University of Trieste (UniTS)*

</div>

---

## Contents

| Folder | Topic | Key files |
|---|---|---|
| [`project1-search/`](#project-1--search-algorithms) | BFS · DFS · UCS · A\* | `search.py` · `searchAgents.py` |
| [`project2-logic/`](#project-2--logic-planning) | Propositional logic · SAT planning | `logic.py` · `logicPlan.py` · `logicAgents.py` |
| [`homeworks/`](#homeworks) | Intelligent agents | `hw1-vacuum-cleaner.ipynb` |
| [`exercises/`](#exercises) | CSP · Adversarial search | `csp.ipynb` · `games.ipynb` |

---

## Project 1 — Search Algorithms

Implementation of classic search algorithms on the **UC Berkeley Pacman** framework.

**Algorithms implemented** in `project1-search/search/search.py`:
- Depth-First Search (DFS)
- Breadth-First Search (BFS)
- Uniform-Cost Search (UCS)
- A\* Search with custom heuristics

**Agents implemented** in `project1-search/search/searchAgents.py`:
- `CornersProblem` — find paths through all four maze corners
- `cornersHeuristic` — admissible heuristic for the corners problem
- `FoodSearchProblem` + `foodHeuristic` — collect all food optimally

**Run it:**

```bash
cd project1-search/search

# BFS on a medium maze
python pacman.py -l mediumMaze -p SearchAgent -a fn=bfs

# A* with Manhattan heuristic
python pacman.py -l bigMaze -p SearchAgent -a fn=astar,heuristic=manhattanHeuristic -z 0.5

# Food heuristic (auto-graded)
python pacman.py -l trickySearch -p AStarFoodSearchAgent
```

---

## Project 2 — Logic Planning

Propositional logic and SAT-based planning for Pacman agents.

**Implemented** in `project2-logic/search/`:
- `logic.py` — propositional logic: `to_cnf()`, `pl_resolution()`, `dpll_satisfiable()`
- `logicPlan.py` — planning as satisfiability: successor-state axioms, action schemas
- `logicAgents.py` — agents that reason via logical inference

**Run it:**

```bash
cd project2-logic/search

# Logic-based Pacman
python pacman.py -p LogicAgent -l testMaze

# Run doctests
python -m doctest -v logic.py
```

---

## Homeworks

### HW1 — Vacuum Cleaner Agent (`homeworks/hw1-vacuum-cleaner.ipynb`)

Implementation of a simple reflex agent and a model-based agent for the vacuum cleaner environment. Explores the PEAS framework and agent architectures.

---

## Exercises

| Notebook | Topic |
|---|---|
| `exercises/csp.ipynb` | Constraint Satisfaction Problems — backtracking, arc consistency |
| `exercises/games.ipynb` | Adversarial search — minimax, alpha-beta pruning |

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install pycosat   # required for Project 2

# Project 1 — no extra dependencies
cd project1-search/search && python pacman.py

# Project 2
cd project2-logic/search && python pacman.py -p LogicAgent
```

> Requires Python 3.x and tkinter for the graphical interface.  
> Run with the `-q` flag (quiet) to disable graphics.

---

## Tech Stack

`Python 3` · `Jupyter` · `pycosat` · UC Berkeley CS188 Pacman framework
