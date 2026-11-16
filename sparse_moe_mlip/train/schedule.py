"""Learning-rate multipliers as a function of training progress."""

import math

from sparse_moe_mlip.train.config import Schedule


def lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    schedule: Schedule,
    *,
    min_mult: float = 0.05,
    decay_fraction: float = 0.2,
) -> float:
    """Return the learning-rate multiplier for a step.

    Warmup rises linearly from zero. Cosine then decays to `min_mult` at the last step;
    warmup-stable-decay holds the peak until the final `decay_fraction` of training and decays
    linearly to `min_mult`, so a run can be extended by restarting its stable phase. Constant and
    plateau hold the peak; plateau's reductions are applied separately (`plateau_update`).

    Args:
        step: current optimizer step
        total_steps: optimizer steps in the whole run
        warmup_steps: steps of linear warmup
        schedule: schedule after warmup
        min_mult: final multiplier
        decay_fraction: share of training spent decaying, for warmup-stable-decay

    Returns:
        Multiplier applied to the peak learning rate

    Raises:
        ValueError: schedule is not recognized

    Examples:
        >>> lr_multiplier(0, 100, 10, Schedule.COSINE)
        0.1
        >>> lr_multiplier(100, 100, 10, Schedule.COSINE)
        0.05
        >>> lr_multiplier(50, 100, 10, Schedule.WSD)
        1.0
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    match schedule:
        case Schedule.CONSTANT | Schedule.PLATEAU:
            return 1.0
        case Schedule.COSINE:
            return min_mult + (1 - min_mult) * 0.5 * (1 + math.cos(math.pi * progress))
        case Schedule.WSD:
            start = 1 - decay_fraction
            if progress < start:
                return 1.0
            return 1 - (1 - min_mult) * (progress - start) / decay_fraction
        case _:
            raise ValueError(f"Unknown schedule: {schedule}")


def plateau_update(
    val: float, ref: float, waited: int, *, patience: int, threshold: float
) -> tuple[float, int, bool]:
    """Advance the plateau detector by one validation result.

    Args:
        val: validation error just measured
        ref: reference error, the last one that counted as an improvement
        waited: evaluations since the reference was set
        patience: evaluations without improvement that make a plateau
        threshold: relative improvement on the reference that counts

    Returns:
        New reference, new count of evaluations waited, and whether a plateau was reached (the
        count then restarts from zero)

    Examples:
        >>> plateau_update(0.95, 1.0, 2, patience=3, threshold=0.01)
        (0.95, 0, False)
        >>> plateau_update(0.995, 1.0, 2, patience=3, threshold=0.01)
        (1.0, 0, True)
    """
    if val < ref * (1 - threshold):
        return val, 0, False
    waited += 1
    if waited >= patience:
        return ref, 0, True
    return ref, waited, False
