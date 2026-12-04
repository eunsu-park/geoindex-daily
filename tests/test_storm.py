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


def test_image_slots_end_before_the_issue_time_and_match_the_daily_window_at_00_ut():
    from geoindex_daily.storm import image_slot_times
    s = image_slot_times("2020-01-05 00:00", 16, 6)
    assert s[0] == pd.Timestamp("2020-01-01 00:00") and s[-1] == pd.Timestamp("2020-01-04 18:00")
    for t in pd.date_range("2020-01-05", periods=8, freq="3h"):
        for n, step in ((16, 6), (48, 2)):
            s = image_slot_times(t, n, step)
            assert len(s) == n and s[-1] < t and t - s[-1] <= pd.Timedelta(hours=step)
            assert s[-1] + pd.Timedelta(hours=step / 2) <= t          # the frame tolerance cannot pass t


def test_window_complete_agrees_with_the_slot_list():
    from geoindex_daily.storm import image_slot_times, window_complete
    grid = pd.date_range("2020-01-01", periods=40, freq="6h")
    ok = pd.Series(True, index=grid)
    ok.iloc[10] = False
    times = pd.date_range("2020-01-03", "2020-01-09", freq="3h")
    got = window_complete(ok, times, 4, 6)
    want = [bool(ok.reindex(image_slot_times(t, 4, 6)).fillna(False).all()) for t in times]
    assert list(got) == want and not all(want) and any(want)


def test_causal_fill_only_takes_earlier_slots():
    from geoindex_daily.storm import causal_fill
    grid = pd.date_range("2020-01-01", periods=30, freq="2h")
    own = pd.Series(True, index=grid)
    own.iloc[:2] = False                          # nothing earlier → neutral, although slot 2 is 2 h later
    own.iloc[5:20] = False                        # 4 is the source up to 24 h (slots 5..16), then neutral
    f = causal_fill(own, 24)
    assert list(f.fill[:2]) == ["neutral", "neutral"] and f.source_slot[:2].isna().all()
    assert (f.fill[5:17] == "earlier").all() and (f.source_slot[5:17] == grid[4]).all()
    assert (f.fill[17:20] == "neutral").all() and f.offset_h.dropna().max() <= 0
    assert (f.source_slot.dropna() <= f.slot_time[f.source_slot.notna()]).all()


def test_cv_folds_keep_years_whole_and_the_purge_separates_windows():
    from geoindex_daily.storm import cv_fold, cv_train_mask
    t = pd.date_range("2010-09-01 03:00", "2022-03-01", freq="3h")
    fold = cv_fold(t)
    assert (fold[t > pd.Timestamp("2022-01-01")] == -1).all() and (fold[t <= pd.Timestamp("2022-01-01")] >= 0).all()
    assert fold[t == pd.Timestamp("2015-01-01 00:00")][0] == 4      # last input bin is on 2014-12-31
    assert fold[t == pd.Timestamp("2015-01-01 03:00")][0] == 0
    for k in range(5):
        tr = cv_train_mask(t, fold, k)
        assert not (tr & (fold == k)).any() and not (tr & (fold < 0)).any()
        gap = np.abs(t[tr].to_numpy()[:, None] - t[fold == k].to_numpy()[None, ::8]).min()
        assert gap >= np.timedelta64(168, "h")                        # every 8th validation origin sampled
        assert tr.sum() > 0.9 * ((fold >= 0) & (fold != k)).sum()


def test_issue_time_frames_reads_the_slots_before_t_and_follows_the_fill_table(tmp_path):
    from geoindex_daily.frames import cache_path
    from geoindex_daily.image_data import IssueTimeFrames
    grid = pd.date_range("2020-01-01", periods=12, freq="2h")
    for i, s in enumerate(grid):
        if i != 5:                                 # slot 5 has no frame of its own
            p = cache_path(tmp_path, "c", s)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, np.full((4, 4), i, np.uint8))
    fill = pd.Series(grid, index=grid)
    fill.iloc[5] = grid[4]                         # earlier slot
    fill.iloc[7] = pd.NaT                          # neutral
    x = IssueTimeFrames(tmp_path, [grid[8] + pd.Timedelta(hours=1)], 5, 2, ("c",), fill=fill, size=4)[0]
    assert x.shape == (1, 5, 4, 4)
    assert [int(v) for v in x[0, :, 0, 0]] == [4, 4, 6, 127, 8]      # slots 4, 5 → 4, 6, 7 → neutral, 8
