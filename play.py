import numpy as np
from sb3_contrib import MaskablePPO

from env import legal, place, show, winner

model = MaskablePPO.load("tictactoe", device="cpu")
board = (0,) * 9
human = input("Go first? (y/n) ").strip().lower() == "y"

while not winner(board) and legal(board):
    if human:
        show(board)
        move = input("Your move (1-9): ").strip()
        if move not in {str(m + 1) for m in legal(board)}:
            print("Invalid")
            continue
        board = place(board, int(move) - 1, -1)
    else:
        obs = np.array(board, dtype=np.float32)
        mask = np.array([c == 0 for c in board])
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        board = place(board, int(action), 1)
    human = not human

show(board)
print({1: "Agent wins", -1: "You win", 0: "Draw"}[winner(board)])