import bz2
import gzip
import lzma
import struct

import numpy as np
import pandas as pd

NA_INT = -2 ** 31


class RObject:
    def __init__(self, typ, value, attrs=None):
        self.typ, self.value, self.attrs = typ, value, attrs or {}


class RdaReader:
    def __init__(self, data):
        self.b, self.p, self.refs = data, 0, []

    def raw(self, n):
        out = self.b[self.p:self.p + n]
        if len(out) != n:
            raise EOFError("unexpected end of data")
        self.p += n
        return out

    def int(self):
        return struct.unpack(">i", self.raw(4))[0]

    def length(self):
        n = self.int()
        if n == -1:
            hi, lo = self.int(), self.int()
            n = (hi << 32) + lo
        return n

    def pairlist_to_dict(self, obj):
        out = {}
        while obj is not None and obj.typ == "list":
            car, tag, cdr = obj.value
            out[tag] = car
            obj = cdr
        return out

    def item(self):
        flags = self.int()
        typ = flags & 0xFF
        has_attr, has_tag = bool(flags & (1 << 9)), bool(flags & (1 << 10))
        if typ == 254:
            return None
        if typ in (253, 252, 251, 250, 242, 241):
            return RObject("special", typ)
        if typ == 255:
            idx = flags >> 8
            if idx == 0:
                idx = self.int()
            return self.refs[idx - 1]
        if typ == 1:
            name = self.item()
            sym = RObject("sym", name.value if name is not None else None)
            self.refs.append(sym)
            return sym
        if typ in (249, 248, 247):
            self.int()
            n = self.int()
            o = RObject("ns", [self.item().value for _ in range(n)])
            self.refs.append(o)
            return o
        if typ == 4:
            o = RObject("env", None)
            self.refs.append(o)
            self.int()
            _, frame, hashtab, _ = self.item(), self.item(), self.item(), self.item()
            o.value = (frame, hashtab)
            return o
        if typ in (2, 6, 3, 5, 17, 239, 240):
            attrs = self.pairlist_to_dict(self.item()) if has_attr else {}
            tag = self.item() if has_tag else None
            car = self.item()
            cdr = self.item()
            return RObject("list", (car, tag.value if tag is not None and tag.typ == "sym" else None, cdr), attrs)
        if typ == 238:
            info, state, attr = self.item(), self.item(), self.item()
            val = self.altrep(info.value[0].value, state)
            attrs = self.pairlist_to_dict(attr) if attr is not None else {}
            return RObject(val.typ, val.value, attrs)
        if typ == 9:
            n = self.int()
            return RObject("chr", None if n == -1 else self.raw(n).decode("utf-8", "replace"))
        if typ in (10, 13):
            n = self.length()
            v = np.frombuffer(self.raw(4 * n), dtype=">i4").astype(np.int64)
            o = RObject("lgl" if typ == 10 else "int", v)
        elif typ == 14:
            n = self.length()
            o = RObject("real", np.frombuffer(self.raw(8 * n), dtype=">f8").astype(np.float64))
        elif typ == 15:
            n = self.length()
            o = RObject("cplx", np.frombuffer(self.raw(16 * n), dtype=">f8"))
        elif typ == 16:
            n = self.length()
            o = RObject("str", [self.item().value for _ in range(n)])
        elif typ in (19, 20):
            n = self.length()
            o = RObject("vec", [self.item() for _ in range(n)])
        elif typ == 24:
            n = self.length()
            o = RObject("raw", self.raw(n))
        else:
            raise ValueError(f"unsupported SEXP type {typ} at byte {self.p}")
        if has_attr:
            o.attrs = self.pairlist_to_dict(self.item())
        return o

    def altrep(self, cls, state):
        if cls == "compact_intseq":
            n, start, inc = state.value
            return RObject("int", (start + inc * np.arange(int(n))).astype(np.int64))
        if cls == "compact_realseq":
            n, start, inc = state.value
            return RObject("real", start + inc * np.arange(int(n)))
        if cls.startswith("wrap_"):
            return state.value[0]
        if cls == "deferred_string":
            arg = state.value[0]
            return RObject("str", [None if (arg.typ == "int" and x == NA_INT) else str(x) for x in arg.value])
        raise ValueError(f"unsupported ALTREP class {cls}")


def read_rda(path):
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    elif raw[:3] == b"BZh":
        raw = bz2.decompress(raw)
    elif raw[:6] == b"\xfd7zXZ\x00":
        raw = lzma.decompress(raw)
    if raw[:5] not in (b"RDX2\n", b"RDX3\n") or raw[5:7] != b"X\n":
        raise ValueError(f"not an XDR .rda file: {raw[:7]!r}")
    rd = RdaReader(raw[7:])
    version = rd.int()
    rd.int(), rd.int()
    if version == 3:
        rd.raw(rd.int())
    return rd.pairlist_to_dict(rd.item())


def _column(obj):
    cls = obj.attrs.get("class")
    cls = cls.value if cls is not None else []
    if obj.typ == "int" and "factor" in cls:
        levels = obj.attrs["levels"].value
        return pd.Categorical.from_codes(np.where(obj.value == NA_INT, -1, obj.value - 1), categories=levels)
    if obj.typ == "int":
        v = obj.value
        return np.where(v == NA_INT, np.nan, v.astype(float)) if (v == NA_INT).any() else v
    if obj.typ == "lgl":
        v = obj.value
        if (v == NA_INT).any():
            return pd.array([None if x == NA_INT else bool(x) for x in v], dtype="boolean")
        return v.astype(bool)
    if obj.typ in ("real", "str"):
        return obj.value
    raise ValueError(f"unsupported column type {obj.typ}")


def rda_to_frame(path):
    obj = next(iter(read_rda(path).values()))
    names = obj.attrs["names"].value
    return pd.DataFrame({n: _column(c) for n, c in zip(names, obj.value)})


def rda_to_csv(rda_path, csv_path):
    df = rda_to_frame(rda_path)
    df.to_csv(csv_path, index=False)
    return df


def load(path):
    df = pd.read_csv(path)
    df = df[(df.pulse >= 30) & (df.sysbp >= 40)].copy()
    df["k"] = df.Killip.map({"I": 0, "II": 1, "III": 2, "IV": 3}).astype(float)
    df["pmi01"] = (df.pmi == "yes").astype(float)
    return df


def as_X(d):
    return dict(age=d.age.values.astype(float), sbp=d.sysbp.values.astype(float), k=d.k.values,
                pulse=d.pulse.values.astype(float), ant=d.ant.values.astype(float), pmi=d.pmi01.values)
