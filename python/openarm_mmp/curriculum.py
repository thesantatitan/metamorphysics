"""Equal-update schedules, including the eager first iteration in each stage."""

from dataclasses import dataclass

BUCKETS = (
    "from_home",
    "pre_grasped_seated",
    "partially_unscrewed",
    "initially_detached",
)
ARMS = ("curriculum", "fast_only", "final_only")


@dataclass(frozen=True)
class Stage:
    index: int
    iterations: int

    @property
    def width(self):
        return 64 + 32 * self.index

    @property
    def substeps(self):
        return 1 << self.index

    @property
    def resistance_randomization(self):
        return 0.1 * (1 + self.index)


def schedule(arm, iterations):
    if arm not in ARMS or iterations < 3:
        raise ValueError("choose an ablation arm and at least three iterations")
    if arm == "curriculum":
        return tuple(
            Stage(i, iterations // 3 + int(i < iterations % 3)) for i in range(3)
        )
    return (Stage(0 if arm == "fast_only" else 2, iterations),)
