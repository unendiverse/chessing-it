import chess
import math
import time
from helpers import pst, flip_pst
import os

board = chess.Board() # The continuously-updating internal board.

# Transposition table.
TRANSPOSITION_TABLE: dict[str, tuple[float, int]] = {}
MAX_TABLE_SIZE = 1000000

# Program mode.
mode = "debug" # Valid: debug, game

class Stats():
    nodes_searched: int = 0
    tt_hits: int = 0
    cutoffs: int = 0
    tt_cleans: int = 0
    def clear(self):
        self.nodes_searched = 0
        self.tt_hits = 0
        self.cutoffs = 0

stats = Stats()


def cleanup_transposition_table():
    if len(TRANSPOSITION_TABLE) > MAX_TABLE_SIZE:
        stats.tt_cleans += 1
        remove_count = int(MAX_TABLE_SIZE * 0.2)
        for _ in range(remove_count):
            TRANSPOSITION_TABLE.popitem()

def board_eval(board: chess.Board) -> float:
    """
    Returns the heuristic value of a board position.
    Mostly materialistic. Takes into account checkmate,
    stalemate, and other game-ending rules.
    """
    score = 0.0
    center_squares = [chess.E4, chess.E5, chess.D4, chess.D5]

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None:
            continue
        if square in center_squares:
            if piece.color == chess.WHITE:
                score += 5
            else:
                score -= 5
        match piece.piece_type:
            case chess.PAWN:
                match piece.color:
                    case chess.WHITE:
                        score += 100
                    case chess.BLACK:
                        score -= 100
            case chess.BISHOP | chess.KNIGHT:
                match piece.color:
                    case chess.WHITE:
                        score += 300
                    case chess.BLACK:
                        score -= 300
            case chess.ROOK:
                match piece.color:
                    case chess.WHITE:
                        score += 500
                    case chess.BLACK:
                        score -= 500
            case chess.QUEEN:
                match piece.color:
                    case chess.WHITE:
                        score += 900
                    case chess.BLACK:
                        score -= 900
            case _:
                pass
        if piece.color == chess.WHITE:
            score += pst[piece.piece_type][square]
        elif piece.color == chess.BLACK:
            score -= flip_pst(pst[piece.piece_type])[square]
    
    mobility_board = board.copy()
    mobility_board.turn = chess.WHITE
    for move in mobility_board.legal_moves:
        if move.to_square in center_squares:
            score += 15
        score += 1
    mobility_board.turn = chess.BLACK
    for move in mobility_board.legal_moves:
        if move.to_square in center_squares:
            score -= 15
        score -= 1

    result = board.outcome()
    if result is None:
        return score
    elif result.winner is None:
        return 0
    elif result.winner == chess.WHITE:
        return math.inf
    elif result.winner == chess.BLACK:
        return -math.inf

def order_moves(board: chess.Board) -> list[chess.Move]:
    scored_moves = []
    for move in board.legal_moves:
        score = 0
        
        # Score captures using MVV-LVA
        if board.is_capture(move):
            attacker = board.piece_at(move.from_square)
            victim = board.piece_at(move.to_square)
            if attacker and victim:
                piece_values = {
                    chess.PAWN: 100,
                    chess.KNIGHT: 280,
                    chess.BISHOP: 320,
                    chess.ROOK: 479,
                    chess.QUEEN: 929
                }
                # MVV-LVA = Victim Value * 10 - Attacker Value
                score = piece_values.get(victim.piece_type, 0) * 10 - piece_values.get(attacker.piece_type, 0)
        
        # Bonus for center control (e4, d4, e5, d5)
        center_squares = {chess.E4, chess.D4, chess.E5, chess.D5}
        if move.to_square in center_squares:
            score += 50

        scored_moves.append((score, move))
    
    return [move for score, move in sorted(scored_moves, reverse=True, key=lambda x: x[0])]

def negamax(node: chess.Board, depth: int, color: bool, alpha: float = -math.inf, beta: float = math.inf):
    """
    The Negamax recursive search algorithm.
    
    Parameters:
        node: The board to search.
        depth: The depth of moves to search to.
        color: The player whose turn it is to move.
        alpha, beta: For A-B pruning.
    
    Returns:
        float: The evaluation of the position.
    """
    stats.nodes_searched += 1
    board_hash = node.fen()
    if board_hash in TRANSPOSITION_TABLE:
        stats.tt_hits += 1
        stored_value, stored_depth = TRANSPOSITION_TABLE[board_hash]
        if stored_depth >= depth:
            return stored_value if color == chess.WHITE else -stored_value
    
    if depth == 0 or node.is_game_over():
        if color == chess.WHITE:
            value = board_eval(node)
        elif color == chess.BLACK:
            value = board_eval(node) * -1
        TRANSPOSITION_TABLE[board_hash] = (value, depth)
        cleanup_transposition_table()
        return value
        
    value = -math.inf

    for move in order_moves(node):
        node.push(move)
        value = max(value, -negamax(node, depth - 1, not color, -beta, -alpha))
        node.pop()
        alpha = max(alpha, value)
        if alpha >= beta:
            stats.cutoffs += 1
            break
    
    TRANSPOSITION_TABLE[board_hash] = (value, depth)
    return value

def think(current_board: chess.Board, depth: int) -> chess.Move:
    """
    Determines and returns the best move for the current player using the negamax algorithm.

    Parameters:
        current_board (chess.Board): The current state of the chess board.
        depth (int): The search depth for the negamax algorithm.

    Returns:
        chess.Move: The best move found for the current player.
    """
    best_move = chess.Move.null()
    best_evaluation = -math.inf
    alpha = -math.inf
    beta = math.inf

    for move in current_board.legal_moves:
        if len(current_board.legal_moves) == 1:
            print(f"Only one legal move: {current_board.san(move)}")
            return move
        board_copy = current_board.copy()
        board_copy.push(move)
        move_eval = -negamax(board_copy, depth=depth, color=board_copy.turn, alpha=-beta, beta=-alpha)
        if mode == "debug":
            print(f"Considering {current_board.san(move)}: {move_eval}")
        if move_eval >= best_evaluation:
            best_move = move
            best_evaluation = move_eval
        alpha = max(alpha, best_evaluation)
    if mode == "debug":
        print(f"Current stats:")
        print(f"Nodes evaluated: {stats.nodes_searched}")
        print(f"A-B cutoffs: {stats.cutoffs}")
        print(f"TT size: {len(TRANSPOSITION_TABLE)}")
        print(f"TT hits: {stats.tt_hits}")
        print(f"TT cleans (total): {stats.tt_cleans}")
    stats.clear()
    return best_move

def debug_main():
    while True:
        move_string = input("Input next move: ")
        try:
            move = board.parse_san(move_string)
        except Exception as e:
            print(e)
            print("Move ignored.")
            continue

        board.push(move)
        print(f"Heuristic eval: {board_eval(board)}")
        engine_move = think(board, depth=4)
        print(f"Engine move: {board.san(engine_move)}")
        board.push(engine_move)

def print_board(board: chess.Board):
    print("  a b c d e f g h") # Print file letters.
    for rank in reversed(chess.RANK_NAMES):
        print(rank + " ", end="") # Print rank numbers when drawing board.
        for file in chess.FILE_NAMES:
            square = chess.parse_square(file + rank)
            if board.piece_at(square):
                print(board.piece_at(square).unicode_symbol(), end="")
                print(" ", end="")
            else: # Add a space on empty squares.
                print("  ", end="")
        print()

def main():
    choice = input("[Would you like to play as white or black?] ").lower().strip()
    if choice == "white":
        player = chess.WHITE
    elif choice == "black":
        player = chess.BLACK
    last_move = board.san(chess.Move.null())
    while True:
        os.system("cls")
        print(f"Last move: {last_move}")
        print_board(board)
        print("--------")
        if board.is_game_over():
            if board.outcome().winner == player:
                print("Player won!")
                quit()
            elif board.outcome().winner is None:
                print("Drawn!")
                quit()
            else:
                print("Computer won!")
                quit()
        if board.turn == player:
            move_string = input("Play a move in SAN. > ")
            try:
                move = board.parse_san(move_string)
                last_move = board.san(move)
                board.push(move)
            except Exception as e:
                print(e)
                print("Move ignored.")
                time.sleep(2)
                continue
        else:
            print("Engine is thinking...")
            engine_move = think(board, depth=4)
            last_move = board.san(engine_move)
            board.push(engine_move)

def uci_main():
    # TODO
    pass
        

if __name__ == "__main__":
    if mode == "debug":
        debug_main()
    elif mode == "game":
        main()