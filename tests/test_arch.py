from datetime import date

import pandas as pd

from dpow import arch


def test_units_put_the_new_ecmwf_months_first_and_skip_what_the_sibling_has(monkeypatch):
    monkeypatch.setattr(arch, "_all_featured", lambda lg: lg == "era5")
    u = arch.units(["stations", "era5"], date(2025, 2, 10))
    assert u[0][0] == "ecens" and u[0][2] < arch.SIBLING_ECENS_FROM
    # a league whose stations are all featured only gets the older ECMWF ENS months
    assert all(ds == "ecens" and m < arch.SIBLING_ECENS_FROM for ds, lg, m in u if lg == "era5")
    assert ("gefs", "stations", pd.Period("2024-12", "M")) in u
    assert not any(m.month in (6, 7, 8, 9) for ds, lg, m in u if lg == "stations")
    assert arch.unit_name("gfs", "stations", pd.Period("2024-12", "M")) == "ens__gfsf__stations-all__2024-12.parquet"
    assert arch.release(pd.Period("2024-12", "M")) == "arch-2024"


def test_round_dates_are_the_siblings(monkeypatch):
    seen = []
    monkeypatch.setattr("dpow.contract.stations", lambda lg: pd.DataFrame(index=["a"]))
    monkeypatch.setattr("dpow.ens_features.init_for_round", lambda rd, lg, ds: rd)
    monkeypatch.setattr("dpow.ens_features.features_for_init",
                        lambda ds, init, st, lg, round_date: seen.append(round_date) or pd.DataFrame({"x": [1]}))
    arch.harvest_unit("gefs", "stations", pd.Period("2021-01", "M"), deadline=float("inf"))
    assert [d.day for d in seen] == [*range(2, 31, 2), 1] and seen[-1] == date(2021, 2, 1)
    seen.clear()
    arch.harvest_unit("gefs", "stations", pd.Period("2021-02", "M"), deadline=float("inf"))
    assert [d.day for d in seen] == list(range(2, 29, 2))
    assert arch.harvest_unit("gefs", "stations", pd.Period("2021-02", "M"), deadline=0) is None


def test_new_stations_get_their_own_units(monkeypatch):
    st = pd.DataFrame({"featured": [True, False, False]}, index=["a", "b", "c"])
    monkeypatch.setattr("dpow.contract.stations", lambda lg: st)
    monkeypatch.setattr(pd, "read_csv", lambda f: pd.DataFrame(
        {"league": ["alps", "alps", "stations"], "station_id": ["b", "gone", "c"]}))
    base, got = arch.unit_stations("alps-new")
    assert base == "alps" and list(got.index) == ["b"]
    assert list(arch.unit_stations("alps")[1].index) == ["a", "b", "c"]
    u = arch.units(["alps-new"], date(2025, 2, 10))
    assert {ds for ds, _, _ in u} >= {"gefs", "ecens", "gfsx", "wndx"} and "hrrr" not in {ds for ds, _, _ in u}
    assert min(m for ds, _, m in u if ds == "gfsx") == arch.EXTRA_FROM
    assert not any(ds in arch.EXTRA for ds, _, _ in arch.units(["alps"], date(2025, 2, 10)))
    m = pd.Period("2024-12", "M")
    assert arch.unit_name("gefs", "alps-new", m) == "ens__gefs__alps-new__2024-12.parquet"
    assert arch.unit_name("gfsx", "alps-new", m) == "ens__gfsx__alps-new__2024-12.parquet"


def test_nohrsc_new_is_the_whole_league_with_the_observers_inputs(monkeypatch):
    st, seen = pd.DataFrame({"featured": [True, False]}, index=["a", "b"]), []
    monkeypatch.setattr("dpow.contract.stations", lambda lg: st)
    base, got = arch.unit_stations("nohrsc-new")
    assert base == "nohrsc" and list(got.index) == ["a", "b"]
    monkeypatch.setattr("dpow.wndx.for_round", lambda lg, rd, s: seen.append((lg, len(s))) or pd.DataFrame({"x": [1]}))
    arch.harvest_unit("wndx", "nohrsc-new", pd.Period("2024-02", "M"), deadline=float("inf"))
    assert set(seen) == {("observers", 2)}
