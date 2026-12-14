"""Supervised final window after the unrelated RGMM position settled.

Valid only for the original pilot interval and existing unspent reservation directory.
The ordinary launcher and its restart/expiry guards remain unchanged.
"""

import asyncio
import json
import logging
import os
import subprocess
import sys
import time

import httpx
import momentum_once as probe

FIRST_UNIT = "btc5m-momentum-once-1212.service"
FINAL = probe.END - 300


def validate(root, stamp):
    start = json.loads((root / "started.json").read_text())
    probe.require(
        start["start"] == probe.START
        and start["end"] == probe.END
        and (probe.START - 300) * 1000 <= start["at"] < probe.START * 1000,
        "wrong_session",
    )
    probe.require(FINAL - 300 <= stamp < FINAL, "outside_final_window")
    probe.require(
        not any((root / f).exists() for f in ("signal.json", "BUILD.json", "result.json", "HALT")),
        "consumed_or_stopped",
    )


def stopped():
    state = subprocess.check_output(
        ["systemctl", "show", FIRST_UNIT, "-p", "ActiveState", "--value"], text=True, timeout=3
    )
    probe.require(state.strip() == "inactive", "first_unit_running")


async def last():
    root = probe.ROOT
    stopped()
    validate(root, time.time())
    probe.exclusive()
    probe.require(probe.check() == 0, "preflight")
    client = probe.connect()
    try:
        with httpx.Client(timeout=6, trust_env=False) as http:
            probe.risk(http)
            probe.store_once(root / "resume.json", dict(at=probe.now(), last=FINAL, end=probe.END))
            probe.log("last_window_only", s=FINAL, deadline=probe.END)
            await asyncio.sleep(max(0, FINAL - 19 - time.time()))
            stopped()
            validate(root, time.time())
            probe.exclusive()
            probe.require(probe.check() == 0, "preflight")
            probe.risk(http)
            tokens, condition = probe.metadata(http, client, FINAL)
            validate(root, time.time())
            await probe.observe(FINAL, tokens, condition, http, client, True)
    finally:
        client.close()


if __name__ == "__main__":
    if sys.argv[1:] != ["--supervised-final-window-1212"]:
        raise SystemExit(2)
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    try:
        asyncio.run(last())
    except Exception as exc:
        probe.log(
            "stopped", reason=str(exc) if isinstance(exc, probe.Guard) else type(exc).__name__
        )
        sys.exit(1)
    else:
        probe.log("finished")
