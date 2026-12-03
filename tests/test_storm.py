import numpy as np
import pandas as pd

from geoindex_daily.storm import eligible, episodes, longest_gap, trigger_ap


def _ap(values):
    return pd.Series(np.asarray(values, float), index=pd.date_range("2020-01-01", periods=len(values), freq="3h"))


def test_trigger_is_the_bin_that_ends_at_the_issue_time_never_a_target_bin():
    ap = _ap([5, 5, 80, 5, 5])
    trig = trigger_ap(ap) >= 48
    # only the issue time right after the storm bin fires; the issue time at the storm bin's own start does not
    assert list(trig) == [False, False, False, True, False]


def test_eligible_needs_complete_inputs_before_and_targets_from_the_issue_time():
    f3 = pd.DataFrame({"ap": _ap(np.arange(10)), "x": 1.0})
    f3.iloc[4, f3.columns.get_loc("x")] = np.nan
    ok = eligible(f3, ["ap", "x"], L_bins=2, H=3)
    # inputs [t-2, t) must avoid bin 4 → t = 5, 6 fail; targets [t, t+3) must exist → t ≤ 7; t ≥ 2 for history
    assert list(np.flatnonzero(ok.to_numpy())) == [2, 3, 4, 7]


def test_episodes_merge_storm_bins_closer_than_the_gap():
    v = [5] * 40
    for i in (2, 3, 8, 30):                       # bin 8 starts 12 h after bin 3 ends; bin 30 is 63 h later
        v[i] = 60
    v[8] = 100
    ep = episodes(_ap(v), gap_hours=24)
    assert len(ep) == 2 and ep.n_storm_bins.tolist() == [3, 1]
    assert ep.peak_ap[0] == 100 and ep.end[0] == _ap(v).index[9]
    assert len(episodes(_ap(v), gap_hours=12)) == 3
    assert ep.attrs["bin_episode"].tolist() == [0, 0, 0, 1]


def test_longest_gap():
    assert longest_gap(np.array([True, False, False, True, False])) == 2
