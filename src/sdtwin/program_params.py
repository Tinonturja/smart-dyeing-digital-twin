"""Parse the step parameters stored in a batch's program record (read only).

Each program record holds a process and its treatments (programs). Each step has a window, line,
function group, function number, theoretical and maximum time, and up to a few compressed parameters
(index, parameter type, value). The meaning of function numbers and parameters is NOT confirmed by
the plant; anything derived from them here is a hypothesis.
"""
import re, zlib
import pandas as pd

PROG_RE = re.compile(r"<programNumber>(-?\d+)</programNumber>(.*?)</steps>", re.S)
STEP_RE = re.compile(r'<step idx="(\d+)">(.*?)</step>', re.S)
PAR_RE = re.compile(r'<compressedParameter idx="(\d+)">\s*<parameterType>(-?\d+)</parameterType>\s*<value>(-?[\d.]+)</value>', re.S)
KEYS = ["window", "line", "functionGroup", "functionNumber", "inputSynchronization", "outputSynchronization", "theoreticalTime", "maxTime"]
TAG = {k: re.compile(rf"<{k}>(-?\d+)</{k}>") for k in KEYS}
PTIME = re.compile(r"<programTime>(-?\d+)</programTime>")


def decode(hexzip):
    return zlib.decompress(bytes.fromhex(hexzip[2:] if hexzip.startswith("0x") else hexzip), 16 + zlib.MAX_WBITS).decode("utf-16-le", "ignore")


def steps(xml, pid):
    rows = []
    for pi, (pnum, body) in enumerate(PROG_RE.findall(xml)):
        pt = PTIME.search(body); ptime = int(pt.group(1)) if pt else -1
        for idx, sb in STEP_RE.findall(body):
            r = {"pid": pid, "prog": pi, "prog_number": int(pnum), "prog_time": ptime, "idx": int(idx)}
            for k in KEYS:
                m = TAG[k].search(sb); r[k] = int(m.group(1)) if m else -1
            for pidx, ptype, val in PAR_RE.findall(sb):
                r[f"p{pidx}"] = float(val); r[f"t{pidx}"] = int(ptype)
            rows.append(r)
    return rows


def table(xml_by_pid):
    return pd.DataFrame([r for pid, x in xml_by_pid.items() for r in steps(x, pid)])
