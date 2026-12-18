"""Shared arm ordering, controller selection and trace layout."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal


class Tracking(IntEnum):
    VERTICAL = 0
    XY_ROTATION = 1
    XY = 2


@dataclass(frozen=True)
class Arm:
    tag: str
    label: str
    force: Literal["fixed", "capped", "conserved"]
    track: Tracking = Tracking.VERTICAL

    @property
    def qp(self):
        return self.force != "fixed"

    @property
    def prefix(self):
        # Preserve the historical capped QP keys in the two older studies.
        return "" if self.tag == "online" else self.tag + "_"


STANDARD = (
    Arm("fixed", "고정", "fixed"),
    Arm("online", "상한 QP", "capped"),
    Arm("conserved", "총합 보존 QP", "conserved"),
)
ABCD = (
    Arm("A", "A 고정 압착력 · 수직 상승", "fixed"),
    Arm("B", "B 고정 압착력 · 수평·회전 추종", "fixed", Tracking.XY_ROTATION),
    Arm("C", "C 총합 보존 QP · 수직 상승", "conserved"),
    Arm("D", "D 총합 보존 QP · 수평·회전 추종", "conserved", Tracking.XY_ROTATION),
)
XY_STUDY = ABCD + (
    Arm("E", "E 고정 압착력 · 수평 추종", "fixed", Tracking.XY),
    Arm("F", "F 총합 보존 QP · 수평 추종", "conserved", Tracking.XY),
)
VERTICAL_AC = (ABCD[0], ABCD[2])


def design(*, conserve=False, abcd=False, xy=False, ac=False):
    if sum((conserve, abcd, xy, ac)) > 1:
        raise ValueError("Select only one comparison")
    if ac:
        return VERTICAL_AC
    if xy:
        return XY_STUDY
    if abcd:
        return ABCD
    return STANDARD if conserve else STANDARD[:2]
