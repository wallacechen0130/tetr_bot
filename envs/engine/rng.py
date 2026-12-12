"""TETR.IO 的方塊隨機數產生器（Park-Miller / MINSTD Lehmer RNG）。

TETR.IO 的 randomizer 都是同一顆 PRNG：Lehmer（MINSTD），
``a = 16807``、``m = 2147483647``，再用 Fisher-Yates 洗牌。
洗牌前陣列的順序固定為 ``ZLOSIJT``。

來源（公開社群資料，2026-12-12 查證）：
* lemoncove/tetrio-bot-docs ``Piece_RNG.md``：
  https://github.com/lemoncove/tetrio-bot-docs/blob/master/Piece_RNG.md
  文件列出五種 randomizer：7-bag、14-bag、classic、pairs、
  total mayhem，全部共用上面的 PRNG 與洗牌方式。
* halp1/triangle（Triangle.js，MIT，npm ``@haelp/teto``）：
  https://github.com/halp1/triangle
  ``src/engine/queue/rng/`` 另有 7+1-bag、7+2-bag、7+x-bag
  三種（每袋多塞 1 / 2 / 依序 3,2,1,1 顆額外方塊再洗牌）；
  其 ``BagType`` 並**沒有** ``"zenith"``，只有在引擎註解提到
  zenith bag 時內部 queue 最小長度由 14 變 6。

Zenith（Quick Play）bag 的結論（實證，非文件宣稱）：
``bagtype="zenith"`` 在公開文件裡沒有獨立演算法。2026-12-12
用 Triangle.js 公開引擎當 oracle 重播本專案下載的 Zenith
前 100 名錄影：以標準 7-bag 重播可存活數百顆、消行率正常
（例：icly 6e5261234b57 活 210 顆 / 72 行、thorguy
020046461f77 活 381 顆 / 140 行），而 14-bag、7+1、7+2、
7+x、classic、pairs、total mayhem 全部在約 32 顆 / 0 行
就 top out。因此 zenith 的方塊順序就是標準 7-bag；
先前重播在約 20–30 顆就死，原因是本專案模擬器的其他機制
（SDF 41 瞬降、重力、DAS 跨顆保留、方向優先序）與官方不同，
不是 bag 不同。後段仍會分歧，主因是 Zenith 垃圾行
（continuous entry、cap、取消、revive 等）尚未完整建模。

這顆 RNG 和本專案原本的 ``SevenBag``（numpy shuffle）**不相容**：
同一個 seed，兩者產生的方塊順序不同。所以要重播 TETR.IO 的
.ttr 錄影、或用錄影的 seed 產生一模一樣的佇列，必須用這顆 RNG。
"""

from __future__ import annotations

from collections import deque

from envs.engine.piece import PIECE_KINDS

_MOD = 2147483647
_MULT = 16807
# TETR.IO 洗牌前的固定順序（彩虹序）
BAG_ORDER: tuple[str, ...] = ("Z", "L", "O", "S", "I", "J", "T")

# 已知 bagtype；"zenith" 依上方實證對應標準 7-bag。
KNOWN_BAGTYPES: tuple[str, ...] = (
    "7-bag",
    "14-bag",
    "classic",
    "pairs",
    "total mayhem",
    "7+1-bag",
    "7+2-bag",
    "7+x-bag",
    "zenith",
)


class ParkMillerRNG:
    """MINSTD Lehmer RNG：state = 16807 * state % 2147483647。"""

    def __init__(self, seed: int) -> None:
        state = int(seed) % _MOD
        if state <= 0:
            state += _MOD - 1
        self.state = state

    def next(self) -> int:
        self.state = (_MULT * self.state) % _MOD
        return self.state

    def next_float(self) -> float:
        return (self.next() - 1) / (_MOD - 1)

    def shuffle(self, values: list[str]) -> list[str]:
        """Fisher-Yates（由尾往頭），與 tetrio.js 的 shuffleArray 相同。"""

        arr = list(values)
        for i in range(len(arr) - 1, 0, -1):
            r = int(self.next_float() * (i + 1))
            arr[i], arr[r] = arr[r], arr[i]
        return arr


class TetrioBag:
    """TETR.IO bag 家族：依 bagtype 產生方塊佇列。

    各型別的差異只在「一袋怎麼組成」，PRNG 與洗牌都相同：
    * 7-bag / zenith：ZLOSIJT 洗一次。
    * 14-bag：ZLOSIJT 兩份一起洗。
    * 7+1-bag / 7+2-bag：七種各一，再隨機多抽 1 / 2 顆一起洗
      （多抽的方塊先消耗 RNG，再洗整袋）。
    * 7+x-bag：前四袋依序多塞 3、2、1、1 顆（額外方塊來自
      另一袋洗好的 ZLOSIJT 依序取用），之後回到標準 7-bag。
    * classic：擲八面骰（七種 + 重擲面），擲到重擲面或與
      上一顆相同就再擲一次。
    * pairs：洗七種取前兩種、各做三顆，再洗這六顆。
    * total mayhem：每顆均勻隨機。
    """

    def __init__(self, seed: int, queue_length: int = 14, bagtype: str = "7-bag") -> None:
        self.rng = ParkMillerRNG(seed)
        self.queue: deque[str] = deque()
        self.queue_length = int(queue_length)
        # zenith 的方塊順序經實證與標準 7-bag 相同（見模組 docstring）。
        self.bagtype = "7-bag" if bagtype == "zenith" else bagtype
        self.requested_bagtype = bagtype
        self._extra: list[str] = []
        self._bag_index = 0
        self._last_classic: str | None = None
        self.fill()

    def _random_piece(self) -> str:
        return BAG_ORDER[int(self.rng.next_float() * len(BAG_ORDER))]

    def _new_bag(self) -> list[str]:
        kind = self.bagtype
        if kind == "14-bag":
            bag = self.rng.shuffle(list(BAG_ORDER) * 2)
        elif kind in ("7+1-bag", "7+2-bag"):
            extra = [self._random_piece() for _ in range(1 if kind == "7+1-bag" else 2)]
            bag = self.rng.shuffle(list(BAG_ORDER) + extra)
        elif kind == "7+x-bag":
            counts = (3, 2, 1, 1)
            need = counts[self._bag_index] if self._bag_index < len(counts) else 0
            while len(self._extra) < need:
                self._extra.extend(self.rng.shuffle(list(BAG_ORDER)))
            extra, self._extra = self._extra[:need], self._extra[need:]
            bag = self.rng.shuffle(list(BAG_ORDER) + extra)
        elif kind == "classic":
            bag = []
            for _ in range(7):
                roll = int(self.rng.next_float() * 8)
                if roll == 7 or BAG_ORDER[roll] == self._last_classic:
                    roll = int(self.rng.next_float() * 7)
                piece = BAG_ORDER[roll]
                self._last_classic = piece
                bag.append(piece)
        elif kind == "pairs":
            first_two = self.rng.shuffle(list(BAG_ORDER))[:2]
            bag = self.rng.shuffle([first_two[0]] * 3 + [first_two[1]] * 3)
        elif kind == "total mayhem":
            bag = [self._random_piece() for _ in range(7)]
        else:  # 7-bag 與未知型別的保守預設
            bag = self.rng.shuffle(list(BAG_ORDER))
        self._bag_index += 1
        return bag

    def fill(self) -> None:
        while len(self.queue) < self.queue_length:
            self.queue.extend(self._new_bag())

    def next(self) -> str:
        self.fill()
        return self.queue.popleft()

    def peek(self, count: int) -> tuple[str, ...]:
        self.fill()
        items = list(self.queue)[:count]
        while len(items) < count:
            items.append(PIECE_KINDS[0])
        return tuple(items)

    def reset(self) -> None:
        self.queue.clear()
        self._extra = []
        self._bag_index = 0
        self._last_classic = None
        self.fill()


class TetrioSevenBag(TetrioBag):
    """TETR.IO 7-bag：每袋 ZLOSIJT 洗一次，保證同種方塊間隔不超過 12 顆。"""

    def __init__(self, seed: int, queue_length: int = 14) -> None:
        super().__init__(seed, queue_length=queue_length, bagtype="7-bag")


def make_bag(bagtype: str | None, seed: int, queue_length: int = 14) -> TetrioBag:
    """依錄影 options.bagtype 建立對應的 bag（zenith -> 7-bag，見上）。"""

    return TetrioBag(seed, queue_length=queue_length, bagtype=bagtype or "7-bag")
