"""Internal helpers shared by the stats functions."""

from numbers import Integral


TAILS = {"right": "greater", "left": "less", "two": "two-sided", "2": "two-sided",
         2: "two-sided"}
ALTERNATIVES = {"greater": "greater", ">": "greater", "less": "less", "<": "less",
                "two-sided": "two-sided", "!=": "two-sided"}
TAIL_NAMES = {"greater": "Right", "less": "Left", "two-sided": "Two"}    # for printed output


def get_direction(tail, alternative) -> str:
    """
    Direction of a test, as 'two-sided', 'less', or 'greater'. It can be given
    as tail or as alternative, and is two-sided if neither is given.
    """
    if tail is not None and alternative is not None:
        raise ValueError("Supply either tail or alternative, not both.")
    if alternative is not None:
        if not isinstance(alternative, str) or alternative not in ALTERNATIVES:
            raise ValueError("alternative must be 'two-sided', 'less', or 'greater'.")
        return ALTERNATIVES[alternative]
    if tail is None:
        return "two-sided"
    if not isinstance(tail, (str, Integral)) or tail not in TAILS:
        message = "tail must be 'right', 'left', or 'two'"
        if isinstance(tail, str) and tail in ALTERNATIVES:
            message += f", or use alternative='{tail}'"
        raise ValueError(message + ".")
    return TAILS[tail]


def check_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")


def check_level(level: float) -> None:
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1, such as 0.95.")


def check_sample_size(n) -> None:
    if n < 1 or n != int(n):
        raise ValueError("n must be a positive whole number.")


def get_p_value(statistic: float, dist, direction: str) -> float:
    if direction == "less":
        return dist.cdf(statistic)
    if direction == "greater":
        return dist.sf(statistic)
    return 2 * dist.sf(abs(statistic))


def dropped_message(count: int, noun: str = "row") -> str:
    """Message for rows, pairs, or values dropped because they are missing."""
    noun += "" if count == 1 else "s"
    if noun.startswith("value"):
        return f"{count} missing {noun} dropped."
    return f"{count} {noun} dropped due to missing values."


def format_table(header, rows, width: int = 55) -> list:
    """
    Lines of a table with a left-aligned first column and right-aligned
    others, at least `width` characters wide.
    """
    columns = list(zip(header, *rows))
    widths = [max(len(cell) for cell in column) for column in columns]
    widths[0] += max(0, width - sum(widths) - 2 * (len(widths) - 1))
    return ["  ".join([row[0].ljust(widths[0])] +
                      [cell.rjust(size) for cell, size in zip(row[1:], widths[1:])])
            for row in (header, *rows)]
