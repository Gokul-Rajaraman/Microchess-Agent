<div align="center">

# ♟️ Microchess Agent: Minimax with Alpha-Beta Pruning on a 5×4 Board

**CS 747 · Foundations of Intelligent and Learning Agents · IIT Bombay (Autumn 2025)**
**Programming Project 3**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Numba](https://img.shields.io/badge/Numba-00A3E0?logo=numba&logoColor=white)](https://numba.pydata.org/)
[![Topic](https://img.shields.io/badge/topic-Game%20Playing%20Agents-8A2BE2)](#)
[![Assignment](https://img.shields.io/badge/📄_Problem_statement-cse.iitb.ac.in-blue)](https://www.cse.iitb.ac.in/~shivaram/teaching/old/cs747-a2025/pa-3/pa3.html)
[![Report](https://img.shields.io/badge/📑_Report-PDF-red)](report/report.pdf)

<img src="assets/microchess_game.gif" width="340" alt="A game of 5x4 Microchess"/>

*A full game of 5×4 Microchess (from the [assignment page](https://www.cse.iitb.ac.in/~shivaram/teaching/old/cs747-a2025/pa-3/pa3.html))*

</div>

---

## 📚 Contents

- [Overview](#-overview)
- [The Game: Microchess](#-the-game-microchess)
- [The Tasks](#-the-tasks)
- [My Agent](#-my-agent)
  - [Evaluation Function](#1-evaluation-function)
  - [Search: Minimax, Alpha-Beta, Adaptive Depth, Time Limit](#2-search)
- [Per-Task Configuration](#-per-task-configuration)
- [Insights](#-insights)
- [Repository Structure & Running](#-repository-structure--running)
- [References](#-references)

---

## 🧭 Overview

This project builds an agent that plays **Microchess**, a version of chess on a **5×4 board**, against a random opponent and against a stronger "rational" opponent, under strict **per-move time** and **search-depth** limits ([official problem statement](https://www.cse.iitb.ac.in/~shivaram/teaching/old/cs747-a2025/pa-3/pa3.html)).

The agent uses classic **adversarial search**: **minimax with alpha-beta pruning**, guided by a hand-made **evaluation function** that combines *material*, *piece-square tables* and *mobility*. The search depth adapts to how many legal moves are available.

---

## ♞ The Game: Microchess

<table>
<tr>
<td width="55%" valign="top">

- **Board:** 5 rows × 4 columns.
- **Pieces per side:** King, Rook, Bishop, Knight, Pawn. A Queen can only appear through promotion.
- Pieces move as in standard chess, except that pawns always move **one** square forward.
- **No castling, no en passant.**
- White moves first. The goal is **checkmate**.
- The board is stored as a **bitboard**: the first 20 bits of an integer, one per square.

**The game ends in a**
- **Win** by checkmate,
- **Draw** by stalemate,
- **Draw** after 20 moves with no capture and no pawn move,
- **Draw** by insufficient material (bare kings, or K+B / K+N).

</td>
<td width="45%" align="center">
<img src="assets/board_representation.png" width="220" alt="Microchess board representation"/><br/>
<sub>Starting position (uppercase = White, lowercase = Black)</sub>
</td>
</tr>
</table>

<details>
<summary><b>🎬 How each piece moves (click to expand the animated gallery)</b></summary>

<br/>

<table>
<tr>
<td align="center"><img src="assets/pieces/king_moves.gif" width="220"/><br/><b>King</b></td>
<td align="center"><img src="assets/pieces/rook_moves.gif" width="220"/><br/><b>Rook</b></td>
<td align="center"><img src="assets/pieces/bishop_moves.gif" width="220"/><br/><b>Bishop</b></td>
</tr>
<tr>
<td align="center"><img src="assets/pieces/knight_moves.gif" width="220"/><br/><b>Knight</b></td>
<td align="center"><img src="assets/pieces/pawn_moves.gif" width="220"/><br/><b>Pawn</b></td>
<td align="center"><img src="assets/pieces/queen_moves.gif" width="220"/><br/><b>Queen</b> (via promotion)</td>
</tr>
</table>

</details>

<details>
<summary><b>🏁 How a game ends (click to expand)</b></summary>

<br/>

<table>
<tr>
<td align="center"><img src="assets/rules/checkmate.png" width="200"/><br/><b>Checkmate</b>: White wins</td>
<td align="center"><img src="assets/rules/stalemate.png" width="200"/><br/><b>Stalemate</b>: draw</td>
<td align="center"><img src="assets/rules/draw_material.png" width="200"/><br/><b>Insufficient material</b>: draw</td>
<td align="center"><img src="assets/rules/pawn_promotion.gif" width="200"/><br/><b>Pawn promotion</b></td>
</tr>
</table>

</details>

---

## 🎯 The Tasks

Each task is scored over **100 games**, with the agent alternating between White and Black. A win scores +1, a draw 0 and a loss −1.

| Task | Opponent | Max search depth | Avg. time per move | Required score |
|:---:|---|:---:|:---:|:---:|
| **1** | Random agent | 2 plies | ≤ 5 ms | ≥ 27 |
| **2** | Rational agent (strategy not disclosed) | 4 plies | ≤ 100 ms | ≥ 20 |
| **3** | "Best agent" vs. random | 5 plies | ≤ 200 ms | ≥ 50 |
| 4 *(optional)* | Class-wide tournament | 5 plies | ≤ 500 ms | – |

<details>
<summary><b>📺 Sample tournament games from the assignment page</b></summary>

<br/>

<table>
<tr>
<td align="center"><img src="assets/tournament_game_white.gif" width="260"/></td>
<td align="center"><img src="assets/tournament_game_black.gif" width="260"/></td>
</tr>
</table>

<sub>Two example games between student agents, as shown on the course page for Task 4.</sub>

</details>

---

## 🧠 My Agent

### 1. Evaluation function

The hardest part of the problem is judging **how good a board position is**. My evaluation is a **sum of three heuristics** from [chessprogramming.org](https://www.chessprogramming.org/Evaluation#Basic_Evaluation_Features), always computed from White's point of view:

$$
\text{eval}(s) = \underbrace{\sum_{p}\pm\,\text{value}(p)}_{\text{material}} \;+\; \underbrace{\sum_{p}\pm\,\text{PST}_p[\text{square}]}_{\text{position}} \;+\; \underbrace{\pm\,10\cdot\#\text{legal moves}}_{\text{mobility}}
$$

A terminal position returns **±100,000** for a win or loss and **0** for a draw.

<table>
<tr>
<td valign="top" width="30%">

**🪙 Material**

| Piece | Value |
|---|---:|
| Pawn | 100 |
| Knight | 320 |
| Bishop | 330 |
| Rook | 500 |
| Queen | 900 |
| King | 20,000 |

<sub>Making the bishop slightly more valuable than the knight (330 vs 320) breaks ties between them and made decisions faster in my experiments.</sub>

</td>
<td valign="top">

**🗺 Piece-square tables (PST)**

Each piece gets a bonus or penalty depending on the square it stands on.

- **Knights** in the corners lose 50 and are best in the centre, where they control more squares.
- **Pawns** earn +50 one step before promotion.
- The **King** prefers to stay on its own back rank.

**🏃 Mobility**

Each legal move is worth 10 points. More options for me and fewer for the opponent is better.

</td>
</tr>
</table>

<div align="center">
<img src="assets/piece_square_tables.png" width="100%" alt="Piece-square table heatmaps used by the agent"/><br/>
<sub>The piece-square tables used by the Task 3 agent (rendered from <a href="agents/task3_agent.py"><code>agents/task3_agent.py</code></a>). They are shown from White's side; for Black the rows are flipped.</sub>
</div>

### 2. Search

<div align="center">
<img src="assets/minimax_tictactoe_tree.jpg" width="760" alt="Minimax on a tic-tac-toe tree"/><br/>
<sub>Minimax illustrated on tic-tac-toe (from the assignment page). MAX picks the child with the highest value and MIN the lowest, with values passed up from the leaves.</sub>
</div>

On top of plain minimax, the agent adds three things:

```mermaid
flowchart TD
    A["Board position"] --> B{"How many legal moves?"}
    B -->|"few (end-game)"| C["Search deeper<br/>(up to max depth)"]
    B -->|"many (opening)"| D["Search shallower"]
    C --> E["Minimax + alpha-beta pruning"]
    D --> E
    E --> F{"Time budget used up?"}
    F -->|no| E
    F -->|yes| G["Return best move found so far"]
```

| Technique | What it does |
|---|---|
| **Alpha-beta pruning** | Keeps track of α (the score MAX is already guaranteed) and β (the score MIN is already guaranteed). As soon as β ≤ α, the remaining moves of that node cannot change the result and are skipped. |
| **Adaptive depth** | Searches deeper when there are few legal moves and shallower when there are many. The **middle and end of the game** decide the result, and that is exactly when the branching factor is small, so deep search is affordable there. An imperfect opening move is rarely fatal. |
| **Time limit** | Every node checks the clock. When the budget runs out the search stops and the agent plays the best move it has found so far. |

<details>
<summary><b>🧩 Core alpha-beta loop (click to expand)</b></summary>

```python
if maximizing_player:
    max_eval = -inf
    for move in legal_moves:
        if time.time() - start_time > time_limit:
            break
        child = chess_obj.copy(); child.make_move(*move_args(move))
        eval_score, _ = self.minimax(child, depth - 1, alpha, beta, False, start_time, time_limit)
        if eval_score > max_eval:
            max_eval, best_move = eval_score, move
        alpha = max(alpha, eval_score)
        if beta <= alpha:          # prune
            break
    return max_eval, best_move
```

</details>

---

## ⚙️ Per-Task Configuration

The same evaluation function is used for every task. Only the depth schedule and the time budget change.

| Task | Depth schedule (by number of legal moves) | Time budget |
|:---:|---|:---:|
| **1** vs. random | depth **2** if ≤ 7 moves, otherwise depth **1** | (≤ 5 ms target) |
| **2** vs. rational | depth **4** if ≤ 5 · depth **3** if ≤ 20 · otherwise **2** | **0.2 s** |
| **3** best agent | depth **5** if ≤ 4 · depth **4** if ≤ 13 · depth **3** if ≤ 20 · otherwise **2** | **0.8 s** |

---

## 💡 Insights

- **Simple features go a long way.** Material, piece-square tables and mobility, combined with a shallow alpha-beta search, are enough for steady play on a 5×4 board. No learned weights were needed.
- **Spend the search budget where it matters.** The number of legal moves is a cheap estimate of the branching factor, so adapting the depth to it keeps the search within the time limit while looking deepest in tactical end-games.
- **Always have a fallback move.** Checking the time inside the search means the agent always returns a legal move before the deadline, and the best one found so far.
- **The evaluation must be symmetric.** Scoring every position from White's point of view, with flipped piece-square tables for Black, lets the same code play either colour. That matters because the autograder swaps colours every game.

---

## 🗂 Repository Structure & Running

```
Microchess-Agent/
├── agents/
│   ├── base_agent.py     # BaseAgent interface (given)
│   ├── task1_agent.py    # vs. random,   depth ≤ 2
│   ├── task2_agent.py    # vs. rational, depth ≤ 4, 0.2 s
│   └── task3_agent.py    # best agent,   depth ≤ 5, 0.8 s
├── report/report.pdf
├── assets/               # GIFs, rule diagrams, PST heatmap
├── references.txt
└── requirements.txt
```

<details>
<summary><b>▶️ How to run</b></summary>

<br/>

The game engine (`minichess/`), the random and rational opponents, `autograder.py` and `visualize_gameplay.py` come with the course starter code, available for Linux, macOS and Windows on the [assignment page](https://www.cse.iitb.ac.in/~shivaram/teaching/old/cs747-a2025/pa-3/pa3.html). The engine is based on [explainable-minichess](https://github.com/patrik-ha/explainable-minichess). Put the files from `agents/` into the starter's `agents/` folder, then:

```bash
python -m pip install -r requirements.txt

python autograder.py --task 1               # vs. random agent
python autograder.py --task 2               # vs. rational agent
python autograder.py --task 3 --save_fens   # best agent, saving FENs for replay

python visualize_gameplay.py --fens_path <path_to_fen_file>   # replay a saved game
```

</details>

---

## 📖 References

1. [Problem statement: CS 747 Programming Project 3 (IIT Bombay, Autumn 2025)](https://www.cse.iitb.ac.in/~shivaram/teaching/old/cs747-a2025/pa-3/pa3.html)
2. [Alpha–beta pruning (Wikipedia)](https://en.wikipedia.org/wiki/Alpha%E2%80%93beta_pruning)
3. [Chess Programming Wiki: Evaluation](https://www.chessprogramming.org/Evaluation#Basic_Evaluation_Features) · [Piece-Square Tables](https://www.chessprogramming.org/Piece-Square_Tables) · [Bitboards](https://www.chessprogramming.org/Bitboards)
4. [Minichess (Wikipedia)](https://en.wikipedia.org/wiki/Minichess) · [explainable-minichess](https://github.com/patrik-ha/explainable-minichess)
5. D. Silver et al., *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*, 2017. [arXiv:1712.01815](https://arxiv.org/abs/1712.01815)

<div align="center"><sub>Course instructor: Prof. Shivaram Kalyanakrishnan · Assignment prepared by the CS 747 TAs · Implementation & report by Gokul R</sub></div>
