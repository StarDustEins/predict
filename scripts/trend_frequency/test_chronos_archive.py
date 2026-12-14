import numpy as np
import pandas as pd
from chronos_archive import DAY, rotating
from chronos_archive_audit import clean, minutes
from chronos_archive_eval import all_spot


def test_first_received_only_and_gaps():
    ts = np.arange(120)
    x = pd.DataFrame(dict(ms=ts * 1000, px=100.0, received=ts + 1.0)).drop(index=60)
    dup = pd.DataFrame(dict(ms=[0, 100], px=[200.0, 250.0], received=[15.0, 16.0]))
    z = clean(pd.concat([dup, x]))
    assert len(z) == 119
    assert z.px.eq(100).all()
    m = minutes(z)
    assert m.loc[0, "average"] == 100
    assert np.isnan(m.loc[60, "average"])


def test_rotating_slots():
    for iv in (15, 60):
        slots = 1440 // iv
        starts = rotating(np.array([0, (slots + 1) * DAY - 60]), iv)
        assert len(starts) == slots
        assert np.all(starts % (iv * 60) == 0)
        assert len(np.unique(starts % DAY)) == slots
        assert (np.diff(starts // DAY) == 1).all()


def test_cutoff_and_terminal_are_separate():
    z = pd.DataFrame(dict(btc=np.arange(350) + 100.0), index=np.arange(350) * 60)
    for iv, offset in [(15, 10), (60, 45)]:
        x = all_spot(iv, z)
        ws = int(x.ws.iloc[0])
        i = ws // 60 + offset
        assert np.isclose(x.distance.iloc[0], 1e4 * np.log((i + 99) / (ws // 60 + 99)))
        altered = z.copy()
        altered.loc[i * 60 :, "btc"] = 1
        y = all_spot(iv, altered)
        assert x.distance.iloc[0] == y.distance.iloc[0]
        assert y.up.iloc[0] != x.up.iloc[0]
