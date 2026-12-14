"""落點（placement）列舉。

採兩階段策略：
1. 在出生列做 BFS（左右移動 + 旋轉含 kick），再直線 hard drop。
2. 對每個落點嘗試「落地後原地旋轉」的另一組候選，用來涵蓋 T-Spin 與部分踢牆。

此近似會漏掉真正需要「先下移再旋轉」的 tuck 型落點，
詳見 docs/06_action_space.md 的已知限制說明。
"""

from __future__ import annotations

from dataclasses import dataclass

from envs.engine.board import Board
from envs.engine.piece import Piece, piece_from_cells, spawn_origin
from envs.engine.srs import hard_drop_row, try_rotate


@dataclass(frozen=True, slots=True)
class Placement:
    """一次完整的落子結果（含是否使用 hold、是否為旋轉落點）。"""

    kind: str
    rotation: int
    cells: tuple[tuple[int, int], ...]
    hold_used: bool = False
    rotated: bool = False
    kick_index: int = 0

    @property
    def used_kick(self) -> bool:
        return self.kick_index > 0

    @property
    def left_column(self) -> int:
        return min(col for _, col in self.cells)

    @property
    def right_column(self) -> int:
        return max(col for _, col in self.cells)

    @property
    def bottom_row(self) -> int:
        return max(row for row, _ in self.cells)

    @property
    def top_row(self) -> int:
        return min(row for row, _ in self.cells)

    def landing_height(self, total_rows: int) -> int:
        """落點底部距離地板的高度（Dellacherie 定義的近似）。"""

        return total_rows - self.bottom_row

    def piece(self) -> Piece:
        return piece_from_cells(self.kind, self.rotation, self.cells)

    def dedup_key(self) -> tuple[str, tuple[tuple[int, int], ...], bool]:
        return (self.kind, self.cells, self.hold_used)


def _reachable_states(
    board: Board,
    kind: str,
    *,
    allow_180: bool,
) -> tuple[int, set[tuple[int, int]]]:
    """在出生列以 BFS 找出所有可達的 (rotation, col) 狀態。"""

    origin_row, origin_col = spawn_origin(kind, board.cols, board.buffer_rows)
    start = (0, origin_col)
    if board.collides(Piece(kind, 0, origin_row, origin_col).cells()):
        return origin_row, set()
    seen: set[tuple[int, int]] = {start}
    stack: list[tuple[int, int]] = [start]
    while stack:
        rotation, col = stack.pop()
        piece = Piece(kind, rotation, origin_row, col)
        for d_col in (-1, 1):
            candidate = piece.moved(0, d_col)
            if board.collides(candidate.cells()):
                continue
            state = (rotation, col + d_col)
            if state not in seen:
                seen.add(state)
                stack.append(state)
        for direction in (1, -1, 2):
            if direction == 2 and not allow_180:
                continue
            rotated, _ = try_rotate(board, piece, direction, allow_180=allow_180)
            if rotated is None:
                continue
            state = (rotated.rotation, rotated.col)
            if state not in seen:
                seen.add(state)
                stack.append(state)
    return origin_row, seen


def _tuck_states(
    board: Board,
    kind: str,
    *,
    allow_180: bool,
) -> list[Piece]:
    """用「帶重力的 BFS」找出包含 tuck 在內的所有可達落點。

    原本的 `_reachable_states` 只在出生列橫向移動／旋轉，之後直接 hard drop，
    因此「先降下去、再塞進屋簷」的 tuck 型落點（多數 T-spin triple / 深層
    spin 必須這樣進）完全找不到。這裡把 soft drop 也當成一種動作：

        state = (row, col, rotation)，動作 = 左/右/旋轉（含 kick）/下降一格

    只在「無法再下降」時視為落點（貼地），最後再 hard drop 正常化 cells。
    狀態數上限約 20×10×4 = 800，每個方塊一次，成本可接受。
    """

    origin_row, origin_col = spawn_origin(kind, board.cols, board.buffer_rows)
    start = Piece(kind, 0, origin_row, origin_col)
    if board.collides(start.cells()):
        return []
    seen: set[tuple[int, int, int]] = {(start.row, start.col, start.rotation)}
    stack: list[Piece] = [start]
    landings: dict[tuple[tuple[int, int], ...], Piece] = {}

    while stack:
        piece = stack.pop()
        below = piece.moved(1, 0)
        grounded = board.collides(below.cells())
        if grounded:
            landed = hard_drop_row(board, piece)
            if not board.collides(landed.cells()):
                landings.setdefault(landed.cells(), landed)

        moves: list[Piece] = []
        for d_col in (-1, 1):
            moved = piece.moved(0, d_col)
            if not board.collides(moved.cells()):
                moves.append(moved)
        if not grounded:
            moves.append(below)
        for direction in (1, -1, 2):
            if direction == 2 and not allow_180:
                continue
            rotated, _kick = try_rotate(board, piece, direction, allow_180=allow_180)
            if rotated is not None:
                moves.append(rotated)

        for candidate in moves:
            state = (candidate.row, candidate.col, candidate.rotation)
            if state in seen:
                continue
            seen.add(state)
            stack.append(candidate)

    return list(landings.values())


def enumerate_placements(
    board: Board,
    kind: str,
    *,
    hold_used: bool = False,
    allow_180: bool = True,
    allow_kicked_placements: bool = True,
    allow_tuck: bool = False,  # 實驗中：正常盤面幾乎找不到額外落點，先預設關閉
) -> list[Placement]:
    """列出指定方塊在目前棋盤上的所有候選落點。"""

    origin_row, states = _reachable_states(board, kind, allow_180=allow_180)
    placements: dict[tuple[str, tuple[tuple[int, int], ...], bool], Placement] = {}
    landing_pieces: list[Piece] = []

    for rotation, col in states:
        piece = hard_drop_row(board, Piece(kind, rotation, origin_row, col))
        if board.collides(piece.cells()):
            continue
        landing_pieces.append(piece)
        placement = Placement(
            kind=kind,
            rotation=piece.rotation,
            cells=piece.cells(),
            hold_used=hold_used,
            rotated=piece.rotation != 0,
            kick_index=0,
        )
        placements.setdefault(placement.dedup_key(), placement)

    if not allow_kicked_placements:
        return list(placements.values())

    kicked: dict[tuple[str, tuple[tuple[int, int], ...], bool], Placement] = {}
    for piece in landing_pieces:
        for direction in (1, -1, 2):
            if direction == 2 and not allow_180:
                continue
            rotated, kick_index = try_rotate(board, piece, direction, allow_180=allow_180)
            if rotated is None:
                continue
            dropped = hard_drop_row(board, rotated)
            if board.collides(dropped.cells()):
                continue
            candidate = Placement(
                kind=kind,
                rotation=dropped.rotation,
                cells=dropped.cells(),
                hold_used=hold_used,
                rotated=True,
                kick_index=kick_index,
            )
            key = candidate.dedup_key()
            if key in placements:
                continue
            kicked.setdefault(key, candidate)

    placements.update(kicked)

    if allow_tuck:
        for piece in _tuck_states(board, kind, allow_180=allow_180):
            candidate = Placement(
                kind=kind,
                rotation=piece.rotation,
                cells=piece.cells(),
                hold_used=hold_used,
                rotated=piece.rotation != 0,
                kick_index=0,
            )
            placements.setdefault(candidate.dedup_key(), candidate)

    return list(placements.values())
