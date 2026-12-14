"""Preserve prior first-signal vetoes, checking the running 90c barrier before ordering."""

import numpy as np
import pandas as pd
from chronos_early_eval import candidates
from chronos_pre90 import OUT, evaluate


def before(o, w):
    x = o.join(w.set_index("ws").first90, on="ws", validate="one_to_one")
    x = x[x.t.lt(x.first90.fillna(np.inf)) & x.ask.le(0.89)].copy()
    x["cap"] = x.cap.clip(upper=0.89)
    return x.drop(columns="first90")


def replay(iv):
    old, p = candidates(iv)
    w = pd.read_csv(OUT / "pre90_clocks.csv").assign(twap=True)
    w = w[w.iv.eq(iv)]
    assert w.ws.tolist() == old.ws.tolist()
    late = before(p["late"], w)
    choices = [late.assign(rule="late")]
    for name in ["simple", "v1"]:
        a = before(p[name], w)
        choices.append(a.assign(rule=name + "_only"))
        choices.append(pd.concat([a, late[~late.ws.isin(a.ws)]]).assign(rule=name + "_first"))
    attempts = pd.concat(choices, ignore_index=True).assign(step=10)
    attempts.to_csv(OUT / f"pre90_prior_orders{iv}.csv", index=False)
    r, g = evaluate(w, iv, attempts, detail_step=10)
    g.to_csv(OUT / f"pre90_prior_fills{iv}.csv", index=False)
    return r


if __name__ == "__main__":
    r = pd.concat([replay(15), replay(60)])
    r.to_csv(OUT / "pre90_prior.csv", index=False)
    print(r.query("period=='all' and delay==2").round(3).to_string(index=False))
