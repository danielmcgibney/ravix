"""Internal helpers shared by the stats functions."""


def check_test_options(alternative: str, alpha: float) -> None:
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("alternative must be 'two-sided', 'less', or 'greater'.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")


def check_level(level: float) -> None:
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1, such as 0.95.")


def check_sample_size(n) -> None:
    if n < 1 or n != int(n):
        raise ValueError("n must be a positive whole number.")


def get_p_value(statistic: float, dist, alternative: str) -> float:
    if alternative == "less":
        return dist.cdf(statistic)
    if alternative == "greater":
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
