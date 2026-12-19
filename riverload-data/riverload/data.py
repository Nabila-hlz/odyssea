"""Participant-side data access. Everything here uses only what is shipped, and only
rows strictly before a scenario's issue time -- for TRAIN scenarios too, so a model
developed on TRAIN behaves exactly as it will on TEST."""
import pathlib
import numpy as np
import pandas as pd

WINDOW_DAYS = 21


class Data:
    def __init__(self, data_dir, split, env=None):
        r = pathlib.Path(data_dir)
        self.split = split
        self.segments = pd.read_csv(r / "reference/segments.csv")
        self.scenarios = pd.read_csv(r / f"{split}/scenarios.csv", parse_dates=["issue_time", "t0"])
        self._issue = dict(zip(self.scenarios.scenario_id, self.scenarios.issue_id))
        if split == "train":
            self._lev = pd.read_parquet(r / "history/levels_hourly.parquet")
            self._q = pd.read_parquet(r / "history/discharge_hourly.parquet")
        else:
            self._lev = {i: g.set_index("timestamp").drop(columns="issue_id")
                         for i, g in pd.read_parquet(r / "test/window_levels_hourly.parquet").groupby("issue_id")}
            self._q = {i: g.set_index("timestamp").drop(columns="issue_id")
                       for i, g in pd.read_parquet(r / "test/window_discharge_hourly.parquet").groupby("issue_id")}
        self._env = env
        self._windows = None

    def _slice(self, src, sid, issue, days):
        a, b = issue - pd.Timedelta(days=days), issue - pd.Timedelta(hours=1)
        if self.split == "train":
            return src.loc[a:b]
        return src[self._issue[sid]].loc[a:b]

    def levels(self, sid, issue, days=WINDOW_DAYS):
        return self._slice(self._lev, sid, issue, days)

    def discharge(self, sid, issue, days=WINDOW_DAYS):
        return self._slice(self._q, sid, issue, days)

    @property
    def windows(self):
        """timetable of every scenario (route x slot x piece, t_enter/t_exit); built on first use"""
        if self._windows is None:
            if self._env is None:
                raise RuntimeError("pass env=Env(...) to Data to build timetables")
            self._windows = pd.concat([self._env.timetable(s) for s in self.scenarios.scenario_id], ignore_index=True)
        return self._windows

    def depth_from_levels(self, lev: pd.DataFrame) -> pd.DataFrame:
        """available depth per RIVER segment = guaranteed + (level - reference level).
        Both are shifted by the same undisclosed datum constant, so it cancels."""
        out = {}
        for _, s in self.segments[self.segments.segment_type == "RIVER"].iterrows():
            out[s.segment_id] = s.guaranteed_depth_cm + (lev[s.gauge_id] - s.ref_level_shifted_cm)
        return pd.DataFrame(out, index=lev.index)
