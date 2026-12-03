"""Step events from raw controller log records of type 12 (read only). LAYOUT IS A HYPOTHESIS.

Working byte layout of the 66-byte payload, inferred from June 2026 batches and checked against the
batch's own program record (see restricted/planned/STEP_EVENTS_CHECK.md); not confirmed by the plant:
  byte 0      event: 1 = step started, 0 = step ended
  byte 1      window
  bytes 8-9   program index within the program record (uint16)
  bytes 16-17 line (uint16)
  byte 26     function group, byte 27 function number
  byte 29     theoretical time (minutes)
  byte 33     number of parameters, then 4 bytes per parameter: 2 flag bytes, value (int16)
Values are as logged (temperatures in C; some rates and times appear to be in tenths).
"""
import struct
import pandas as pd


def records(hexdata, types=(12,)):
    b = bytes.fromhex(hexdata[2:] if hexdata.startswith("0x") else hexdata); i = 0; out = []
    while i + 12 <= len(b):
        typ, ts, ln = struct.unpack_from("<III", b, i)
        if ln > len(b) - i - 12:
            break
        if typ in types:
            out.append((typ, ts, b[i + 12:i + 12 + ln]))
        i += 12 + ln
    return out


def parse12(ts, p):
    if len(p) < 34:
        return None
    n = p[33]; vals = []; flags = []
    for k in range(min(n, 7)):
        o = 34 + 4 * k
        if o + 4 <= len(p):
            flags.append(p[o + 1]); vals.append(struct.unpack_from("<h", p, o + 2)[0])
    return {"ts": ts, "event": p[0], "window": p[1], "prog": struct.unpack_from("<H", p, 8)[0],
            "line": struct.unpack_from("<H", p, 16)[0], "fg": p[26], "fn": p[27], "theo": p[29], "npar": n,
            **{f"v{k + 1}": v for k, v in enumerate(vals)}, **{f"f{k + 1}": f for k, f in enumerate(flags)}}


def events(pid, hexdata):
    rows = [parse12(ts, p) for _, ts, p in records(hexdata)]
    return pd.DataFrame([dict(r, pid=pid) for r in rows if r is not None])
