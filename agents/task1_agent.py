from minichess.chess.fastchess import Chess
from .base_agent import BaseAgent
import random
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves
import numpy as np
import time

class Task1Agent(BaseAgent):
    def __init__(self, name="Task1Agent"):
        super().__init__(name)
        self.max_depth = 2
        self.PIECE_VALUES = np.array([100, 320, 330, 500, 900, 20000], dtype=np.int32)
        self.PAWN_PST = np.array([
            [0,   0,   0,   0],
            [50,  50,  50,  50],
            [10,  20,  20,  10],
            [5,   10,  10,  5],
            [0,   0,   0,   0]
        ], dtype=np.int32)

        self.KNIGHT_PST = np.array([
            [-50, -40, -40, -50],
            [-40, -20, -20, -40],
            [-30,  0,   0,  -30],
            [-40, -20, -20, -40],
            [-50, -40, -40, -50]
        ], dtype=np.int32)

        self.BISHOP_PST = np.array([
            [-20, -10, -10, -20],
            [-10,  5,   5,  -10],
            [-10,  10,  10, -10],
            [-10,  5,   5,  -10],
            [-20, -10, -10, -20]
        ], dtype=np.int32)

        self.ROOK_PST = np.array([
            [0,  0,  0,  0],
            [10, 10, 10, 10],
            [-5, 0,  0, -5],
            [0,  0,  0,  0],
            [0,  0,  0,  0]
        ], dtype=np.int32)

        self.QUEEN_PST = np.array([
            [-20, -10, -10, -20],
            [-10,  0,   0,  -10],
            [-10,  5,   5,  -10],
            [-10,  0,   0,  -10],
            [-20, -10, -10, -20]
        ], dtype=np.int32)

        self.KING_PST = np.array([
            [-30, -40, -40, -30],
            [-30, -40, -40, -30],
            [-30, -40, -40, -30],
            [-30, -40, -40, -30],
            [-20, -10, -10, -20]
        ], dtype=np.int32)

        self.PST_TABLES = [self.PAWN_PST, self.KNIGHT_PST, self.BISHOP_PST, self.ROOK_PST, self.QUEEN_PST, self.KING_PST]

    def evaluate_board(self, chess_obj):
        result = chess_obj.game_result()
        if result is not None:
            if result == 1: return 100000 #win for white
            elif result == -1: return -100000 #loss for white
            return 0 #draw
        score = 0
        for i in range(5):
            for j in range(4):
                piece, color = chess_obj.any_piece_at(i, j)
                if piece == -1:
                    continue
                mat_val = self.PIECE_VALUES[piece]
                pst = self.PST_TABLES[piece]
                row = i if color == 1 else (4 - i)
                pos_val = pst[row][j]
                total_val = mat_val + pos_val
                score += total_val if color == 1 else -total_val
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        mobility = len(legal_moves) * 10
        if chess_obj.turn == 1:
            score += mobility
        else:
            score -= mobility
        return score

    def minimax(self, chess_obj, depth, alpha, beta, maximizing_player):
        result = chess_obj.game_result()
        if result is not None or depth == 0:
            return self.evaluate_board(chess_obj)
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        if maximizing_player:
            max_eval = -float('inf')
            for move in legal_moves:
                i, j = move[0]
                dx, dy = move[1]
                promo = move[2]
                new_board = chess_obj.copy()
                new_board.make_move(i, j, dx, dy, promo)
                eval = self.minimax(new_board, depth-1, alpha, beta, False)
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = float('inf')
            for move in legal_moves:
                i, j = move[0]
                dx, dy = move[1]
                promo = move[2]
                new_board = chess_obj.copy()
                new_board.make_move(i, j, dx, dy, promo)
                eval = self.minimax(new_board, depth-1, alpha, beta, True)
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha:
                    break
            return min_eval

    def move(self, chess_obj: Chess):
        ### Your code goes here ###
        ''' right now the behaves similar to a random agent, picking moves uniformly randomly, change it to 
        design your agent
        '''
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        if not legal_moves:
            return None
        maximizing = (chess_obj.turn == 1)
        best_move = None
        best_value = -float('inf') if maximizing else float('inf')
        num_moves = len(legal_moves)
        # Using an adaptive depth
        if num_moves <= 7:
            depth = 2
        else:
            depth = 1
        alpha = -float('inf')
        beta = float('inf')
        for move in legal_moves:
            i, j = move[0]
            dx, dy = move[1]
            promo = move[2]
            new_board = chess_obj.copy()
            new_board.make_move(i, j, dx, dy, promo)
            value = self.minimax(new_board, depth-1, alpha, beta, not maximizing)
            if maximizing:
                if value > best_value:
                    best_value = value
                    best_move = move
                alpha = max(alpha, value)
            else:
                if value < best_value:
                    best_value = value
                    best_move = move
                beta = min(beta, value)
        return best_move

    ### Any other utility functions you want to define for your agent.
    def reset(self,): ...
