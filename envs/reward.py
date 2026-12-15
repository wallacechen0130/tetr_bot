"""Reward System：把 StepEvents 轉成純量 reward 與各分量明細。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from envs.engine.board import bumpiness_from_grid, heights_from_grid, holes_from_grid, max_height_from_grid
from envs.engine.events import StepEvents
from envs.engine.rules import ClearType
from envs.engine.simulator import GameSnapshot

#: 「原版手感」獎勵（human-control-il-ppo 分支新增）：盡量貼近遊戲本身的
#: 計分感覺，少用 shaping，讓 PPO 學到和玩家一樣的動機。
#: 死亡 -10；消 1 行 0、2 行 +1、3 行 +2、4 行（Tetris）+4；
#: Combo 每多一級 +0.5；B2B 困難消除額外 +2（固定值，不乘倍率）；
#: Perfect Clear +4；T-Spin 依消行數給 2/4/6（比同行數難做，給雙倍），
#: T-Spin mini 全部 0（_TSPIN_KEYS 把 mini 變體都對應到 tspin_mini）。
#: 其餘 shaping（存活、洞、高度、垃圾行）全部歸零。
ORIGINAL_REWARD: dict[str, Any] = {
    "survival_per_step": 0.0,
    "single": 0.0,
    "double": 1.0,
    "triple": 2.0,
    "tetris": 4.0,
    "tspin_mini": 0.0,
    "tspin_single": 2.0,
    "tspin_double": 4.0,
    "tspin_triple": 6.0,
    "combo_bonus_per_level": 0.5,
    "combo_bonus_cap": 5,
    "b2b_multiplier": 1.0,
    "b2b_flat": 2.0,
    "perfect_clear": 4.0,
    "top_out": -10.0,
    "garbage_sent_per_line": 0.0,
    "garbage_received_per_line": 0.0,
    "garbage_efficiency": 0.0,
    "new_hole": 0.0,
    "hole_state": 0.0,
    "height_state": 0.0,
    "height_threshold": 12.0,
    "bumpiness_state": 0.0,
    "flat_bonus_per_unit": 0.0,
    "flat_bonus_ref": 6.0,
    "zero_hole_bonus": 0.0,
    "well_bonus": 0.0,
    "well_min_height": 4.0,
    "well_depth_scale": 0.0,
    "well_gap_bonus": 0.0,
    "well_gap_cap": 6.0,
    "piece_lock_bonus": 0.0,
    "survival_start": 0.0,
    "survival_decay_per_frame": 0.0,
    "survival_floor": 0.0,
    "speed_bonus_max": 0.0,
    "speed_bonus_frames": 60.0,
    "schedule": {"survival_phase_fraction": 0.0, "survival_multiplier": 1.0, "attack_multiplier_late": 1.0},
}

DEFAULT_REWARD: dict[str, Any] = {
    "survival_per_step": 0.01,
    "single": 1.0,
    "double": 3.0,
    "triple": 6.0,
    "tetris": 12.0,
    "tspin_mini": 4.0,
    "tspin_single": 8.0,
    "tspin_double": 14.0,
    "tspin_triple": 20.0,
    "combo_bonus_per_level": 0.5,
    "combo_bonus_cap": 10,
    "b2b_multiplier": 1.5,
    "perfect_clear": 30.0,
    "top_out": -20.0,
    "garbage_sent_per_line": 0.4,
    "garbage_received_per_line": -0.3,
    "garbage_efficiency": 0.2,
    "new_hole": -0.5,
    "hole_state": -0.05,
    "height_state": -0.02,
    "height_threshold": 12.0,
    "bumpiness_state": -0.05,
    "flat_bonus_per_unit": 0.0,
    "flat_bonus_ref": 6.0,
    "zero_hole_bonus": 0.0,
    "well_bonus": 0.0,
    "well_min_height": 4.0,
    "well_depth_scale": 0.0,
    "well_gap_bonus": 0.0,
    "well_gap_cap": 6.0,
    "piece_lock_bonus": 0.0,
    "survival_start": 0.01,
    "survival_decay_per_frame": 0.0,
    "survival_floor": 0.01,
    "speed_bonus_max": 0.0,
    "speed_bonus_frames": 60.0,
    "schedule": {
        "survival_phase_fraction": 0.2,
        "survival_multiplier": 1.5,
        "attack_multiplier_late": 1.5,
    },
}

_LINE_CLEAR_KEYS: dict[ClearType, str] = {
    ClearType.SINGLE: "single",
    ClearType.DOUBLE: "double",
    ClearType.TRIPLE: "triple",
    ClearType.TETRIS: "tetris",
}

_TSPIN_KEYS: dict[ClearType, str] = {
    ClearType.TSPIN_MINI: "tspin_mini",
    ClearType.TSPIN_MINI_SINGLE: "tspin_mini",
    ClearType.TSPIN_MINI_DOUBLE: "tspin_mini",
    ClearType.TSPIN_MINI_TRIPLE: "tspin_mini",
    ClearType.TSPIN_SINGLE: "tspin_single",
    ClearType.TSPIN_DOUBLE: "tspin_double",
    ClearType.TSPIN_TRIPLE: "tspin_triple",
}


@dataclass
class RewardCalculator:
    """依 config 計算 reward；同時回傳各分量方便除錯與 TensorBoard 記錄。"""

    config: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_REWARD))

    def __post_init__(self) -> None:
        merged = dict(DEFAULT_REWARD)
        merged.update(self.config or {})
        self.config = merged

    def set_progress(self, progress: float) -> None:
        """設定課程進度（0..1），用來在 PPO 前後段調整權重。"""

        self.progress = float(np.clip(progress, 0.0, 1.0))

    progress: float = 0.0
    _piece_age: int = 0  # 目前這顆方塊已經過幾幀（spawn → lock 的計時）

    # ------------------------------------------------------------------ 主計算
    def compute(
        self,
        events: StepEvents,
        before: GameSnapshot,
        after: GameSnapshot,
    ) -> tuple[float, dict[str, float]]:
        cfg = self.config
        schedule = cfg.get("schedule", {})
        phase = float(schedule.get("survival_phase_fraction", 0.2))
        in_survival_phase = self.progress < phase
        survival_scale = float(schedule.get("survival_multiplier", 1.5)) if in_survival_phase else 1.0
        attack_scale = 1.0 if in_survival_phase else float(schedule.get("attack_multiplier_late", 1.5))

        components: dict[str, float] = {}
        # 每顆方塊的計時：spawn → lock 花了幾幀。
        # survival 從 survival_start 隨方塊年齡線性下降到 survival_floor，
        # 放得越快分數越高（speed_bonus），拖著不放會一路被扣。
        pieces_before = int(getattr(before, "pieces_placed", 0))
        pieces_after = int(getattr(after, "pieces_placed", 0))
        if pieces_after < pieces_before:  # 新的一局
            self._piece_age = 0
        self._piece_age += 1
        start = float(cfg.get("survival_start", cfg["survival_per_step"]))
        decay = float(cfg.get("survival_decay_per_frame", 0.0))
        floor = float(cfg.get("survival_floor", cfg["survival_per_step"]))
        components["survival"] = max(floor, start - decay * self._piece_age) * survival_scale
        if pieces_after > pieces_before:
            fast_frames = max(1.0, float(cfg.get("speed_bonus_frames", 60.0)))
            components["speed_bonus"] = float(cfg.get("speed_bonus_max", 0.0)) * max(
                0.0, 1.0 - self._piece_age / fast_frames
            )
            self._piece_age = 0
        else:
            components["speed_bonus"] = 0.0
        components["piece_lock"] = float(cfg.get("piece_lock_bonus", 0.0)) * max(0, pieces_after - pieces_before)

        clear_value = 0.0
        if events.clear_type in _LINE_CLEAR_KEYS:
            clear_value = float(cfg[_LINE_CLEAR_KEYS[events.clear_type]])
        elif events.clear_type in _TSPIN_KEYS:
            clear_value = float(cfg[_TSPIN_KEYS[events.clear_type]])
        components["line_clear"] = clear_value

        if clear_value > 0.0 and events.b2b_active:
            components["b2b"] = clear_value * (float(cfg["b2b_multiplier"]) - 1.0)
            # 原版手感設定：B2B 困難消除固定 +2（不乘倍率）。
            components["b2b"] += float(cfg.get("b2b_flat", 0.0))
        else:
            components["b2b"] = 0.0

        combo_level = min(events.combo, int(cfg["combo_bonus_cap"]))
        components["combo"] = float(cfg["combo_bonus_per_level"]) * max(0, combo_level - 1)
        components["perfect_clear"] = float(cfg["perfect_clear"]) if events.perfect_clear else 0.0
        components["top_out"] = float(cfg["top_out"]) if events.top_out else 0.0

        components["garbage_sent"] = (
            float(cfg["garbage_sent_per_line"]) * events.attack_sent * attack_scale
        )
        components["garbage_received"] = float(cfg["garbage_received_per_line"]) * events.garbage_applied
        components["garbage_efficiency"] = (
            float(cfg["garbage_efficiency"]) * (events.attack_sent / max(1, events.lines_cleared))
            if events.attack_sent
            else 0.0
        )

        holes_before = holes_from_grid(before.board)
        holes_after = holes_from_grid(after.board)
        height_after = max_height_from_grid(after.board)
        bumpiness_after = bumpiness_from_grid(after.board)

        components["new_hole"] = float(cfg["new_hole"]) * max(0, events.holes_created)
        components["hole_state"] = float(cfg["hole_state"]) * (holes_after - holes_before)
        components["height_state"] = (
            float(cfg["height_state"]) * max(0.0, height_after - float(cfg["height_threshold"]))
        )
        components["bumpiness_state"] = float(cfg["bumpiness_state"]) * bumpiness_after

        # 正向平整度獎勵（越平加越多，不扣分）：
        #   flat_bonus = per_unit * max(0, ref - bumpiness_after)
        #   bumpiness 超過 ref 只是拿不到加分（不會被扣），避免「快點死就不會被扣」的擺爛捷徑。
        #   zero_hole_bonus：盤面沒有洞時每步額外加分。
        components["flat_bonus"] = float(cfg.get("flat_bonus_per_unit", 0.0)) * max(
            0.0, float(cfg.get("flat_bonus_ref", 6.0)) - bumpiness_after
        )
        components["zero_hole_bonus"] = (
            float(cfg.get("zero_hole_bonus", 0.0)) if holes_after == 0 else 0.0
        )

        # 井（well）加分：盤面「剛好只有一欄是空的」、且其他欄都已疊到 well_min_height 以上
        # 就每步加 well_bonus。正向加分、不扣分 → 鼓勵疊高留一條乾淨的井給 I 方塊消四行。
        well_bonus = float(cfg.get("well_bonus", 0.0))
        if well_bonus > 0.0:
            heights = heights_from_grid(after.board)
            empty = heights == 0
            if int(empty.sum()) == 1 and int(heights[~empty].min(initial=0)) >= int(cfg.get("well_min_height", 4.0)):
                depth = int(heights[~empty].min(initial=0)) - int(cfg.get("well_min_height", 4.0))
                components["well_bonus"] = well_bonus * (1.0 + float(cfg.get("well_depth_scale", 0.0)) * max(0, depth))
            else:
                components["well_bonus"] = 0.0
        else:
            components["well_bonus"] = 0.0

        # 連續的「谷／井」形狀加分：對每一欄，看它比左右鄰居低多少（邊欄看唯一的鄰居）。
        #   谷深 = max(0, min(鄰居高度) - 本欄高度)，上限 well_gap_cap
        #   well_gap_bonus * 總谷深（每步）。比「剛好一欄是空的」寬鬆得多，
        #   在還沒築出完整井之前就能給出梯度（v3 實測 well_bonus 幾乎從未觸發）。
        gap_bonus = float(cfg.get("well_gap_bonus", 0.0))
        if gap_bonus > 0.0:
            hs = heights_from_grid(after.board).astype(float)
            cap = float(cfg.get("well_gap_cap", 6.0))
            total_gap = 0.0
            for i in range(hs.size):
                neigh = []
                if i > 0: neigh.append(hs[i - 1])
                if i + 1 < hs.size: neigh.append(hs[i + 1])
                if neigh:
                    total_gap += min(cap, max(0.0, float(min(neigh)) - float(hs[i])))
            components["well_gap_bonus"] = gap_bonus * total_gap
        else:
            components["well_gap_bonus"] = 0.0

        total = float(sum(components.values()))
        components["total"] = total
        return total, components
