"""The three snow futures: snowy winter weeks for each winter after today.

Snow days lost from the whole snow season, by late century, as in Mills et al. 2013 (main p. 3):
40 days under the moderate future (RCP4.5) and 69 under the severe one (RCP8.5). Losses are
counted from today and grow in a straight line, one step each winter, until the middle of
Mills's late-century years (2070-2099). They then stay the same to 2100, so no future goes
beyond the published losses.

A square's winter loses the same share as its whole snow season. A season shorter than the
loss is gone entirely, so its winter has no snowy weeks, never fewer.
"""

TODAY = 2026  # the last winter with snow data, December 2025 to March 2026
LAST_WINTER = 2100
FULL_LOSS_WINTER = 2085  # middle of 2070-2099
FUTURES = {"none": 0, "moderate": 40, "severe": 69}  # snow days lost by late century


def days_lost(future, winter):
    """Snow days lost from the whole season in a winter, counted from today."""
    progress = min(1, max(0, (winter - TODAY) / (FULL_LOSS_WINTER - TODAY)))
    return FUTURES[future] * progress


def future_snow_changes(weeks_today, season_days_today, future):
    """[winter, snowy weeks] for every winter after today in which the snow is new.

    weeks_today is the square's winter snow today, and season_days_today its whole snow
    season today, in days. Winters whose snow is the same as the winter before are left out,
    so the future with no further loss adds nothing.
    """
    if season_days_today <= 0:
        raise ValueError(f"a snow season of {season_days_today} days cannot shrink")
    changes, previous = [], weeks_today
    for winter in range(TODAY + 1, LAST_WINTER + 1):
        share_left = max(0.0, 1 - days_lost(future, winter) / season_days_today)
        weeks = round(weeks_today * share_left, 3)
        if weeks != previous:
            changes.append([winter, weeks])
            previous = weeks
    return changes
