"""Chess engine tool: best move for a FEN position via Stockfish."""

import os
import shutil
from typing import Any

import chess
import chess.engine
from pydantic import BaseModel, Field

from quarry.tools.errors import ToolError

DESCRIPTION = (
    "Use for the best move in a chess position; first transcribe the board into FEN, "
    "including the side to move."
)
ANALYSIS_LIMIT = chess.engine.Limit(time=3.0, depth=30)
PV_PLIES = 6


class ChessInput(BaseModel):
    fen: str = Field(description="Position in FEN, including the side to move.")


def find_stockfish() -> str:
    candidates = [
        os.environ.get("STOCKFISH_PATH"),
        shutil.which("stockfish"),
        "/usr/games/stockfish",
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise ToolError("stockfish binary not found (set STOCKFISH_PATH)")


def _format_score(score: chess.engine.PovScore) -> str:
    # relative = from the point of view of the side to move
    relative = score.relative
    mate = relative.mate()
    if mate is not None:
        return f"mate in {mate}" if mate > 0 else f"mated in {-mate}"
    return f"{relative.score()} cp"


def run_chess(args: BaseModel) -> list[dict[str, Any]]:
    assert isinstance(args, ChessInput)
    try:
        board = chess.Board(args.fen)
    except ValueError as exc:
        raise ToolError(f"invalid FEN ({exc}); re-read the board and the side to move") from exc
    if not board.is_valid():
        flags = [s.name for s in chess.Status if s != chess.Status.VALID and s in board.status()]
        raise ToolError(
            f"invalid position: {', '.join(flags)}. Re-read the board; check the side to move."
        )
    with chess.engine.SimpleEngine.popen_uci(find_stockfish()) as engine:
        info = engine.analyse(board, ANALYSIS_LIMIT)
    pv = info.get("pv", [])[:PV_PLIES]
    if not pv:
        raise ToolError("no legal moves in this position")
    replay = board.copy()
    san_moves: list[str] = []
    for move in pv:
        san_moves.append(replay.san(move))
        replay.push(move)
    score = _format_score(info["score"])
    text = f"Best move: {san_moves[0]}\nLine: {' '.join(san_moves)}\nScore (side to move): {score}"
    return [{"type": "text", "text": text}]
