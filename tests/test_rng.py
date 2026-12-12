"""Park-Miller RNG（TETR.IO 方塊隨機數）測試。

對照來源：lemoncove/tetrio-bot-docs Piece_RNG.md 的 JS 參考實作
與 tetrio-tui 的 ParkMiller（兩個獨立實作，同一演算法）。
測試內的 _reference_shuffle 是依文件偽代碼獨立寫的，不 import
被測的模組，避免自己測自己。
"""

from __future__ import annotations

from envs.engine.rng import BAG_ORDER, ParkMillerRNG, TetrioSevenBag, make_bag


def _reference_shuffle(seed: int) -> list[str]:
    """依文件偽代碼獨立實作的 Fisher-Yates（由尾往頭）。"""

    state = seed % 2147483647
    if state <= 0:
        state += 2147483646

    def next_float() -> float:
        nonlocal state
        state = (16807 * state) % 2147483647
        return (state - 1) / 2147483646

    arr = list(BAG_ORDER)
    for i in range(len(arr) - 1, 0, -1):
        r = int(next_float() * (i + 1))
        arr[i], arr[r] = arr[r], arr[i]
    return arr


def test_first_bag_matches_reference() -> None:
    for seed in (1, 42, 1295676821, 550069346):
        assert TetrioSevenBag(seed).peek(7) == tuple(_reference_shuffle(seed))


def test_bag_is_permutation_and_deterministic() -> None:
    bag = TetrioSevenBag(123)
    first = [bag.next() for _ in range(7)]
    assert sorted(first) == sorted(BAG_ORDER)
    # 同一個 seed 重新產生一次應完全相同
    bag2 = TetrioSevenBag(123)
    assert [bag2.next() for _ in range(7)] == first
    bag3 = TetrioSevenBag(123)
    bag4 = TetrioSevenBag(123)
    assert [bag3.next() for _ in range(14)] == [bag4.next() for _ in range(14)]


def test_two_bags_cover_all_pieces_twice() -> None:
    bag = TetrioSevenBag(7)
    pieces = [bag.next() for _ in range(14)]
    assert sorted(pieces) == sorted(list(BAG_ORDER) * 2)


def test_zenith_bag_is_standard_seven_bag() -> None:
    """bagtype="zenith" 經錄影 oracle 實證等同標準 7-bag（見 rng.py）。

    icly 的 Zenith 錄影 6e5261234b57（seed 1467874718）前 14 顆
    以 7-bag 重播與公開引擎 Triangle.js 逐顆棋盤一致。
    """

    zenith = make_bag("zenith", 1467874718)
    assert [zenith.next() for _ in range(14)] == list("SOJTLIZSLOTZIJ")
    seven = make_bag("7-bag", 1467874718)
    zenith2 = make_bag("zenith", 1467874718)
    assert [zenith2.next() for _ in range(70)] == [seven.next() for _ in range(70)]


def test_other_bagtypes_produce_valid_pieces() -> None:
    for bagtype in ("14-bag", "classic", "pairs", "total mayhem", "7+1-bag", "7+2-bag", "7+x-bag"):
        bag = make_bag(bagtype, 42)
        pieces = [bag.next() for _ in range(35)]
        assert all(piece in BAG_ORDER for piece in pieces), bagtype
    # 14-bag 前 14 顆每種恰好兩顆
    bag14 = make_bag("14-bag", 42)
    assert sorted(bag14.next() for _ in range(14)) == sorted(list(BAG_ORDER) * 2)


def test_next_float_range() -> None:
    rng = ParkMillerRNG(99)
    for _ in range(1000):
        value = rng.next_float()
        assert 0.0 <= value < 1.0
