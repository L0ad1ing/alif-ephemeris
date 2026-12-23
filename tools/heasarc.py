"""Tiny HEASARC TAP client returning rows from a VOTable (development tool)."""
import base64, math, socket, struct, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

BASE = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync"


# VOTable BINARY serialisation: big-endian, fixed-width fields packed row after row (scalar numeric columns only)
_CODES = {"short": "h", "int": "i", "long": "q", "float": "f", "double": "d"}


def _binary_rows(table, ns):
    stream = table.find(".//v:BINARY/v:STREAM", ns)
    if stream is None:
        return []
    fmt, nulls = ">", []
    for f in table.findall("v:FIELD", ns):
        kind = f.get("datatype")
        if kind not in _CODES or f.get("arraysize") not in (None, "1"):
            raise ValueError(f"column {f.get('name')} ({kind}) is not a plain number; the binary reader does not support it")
        fmt += _CODES[kind]
        v = f.find("v:VALUES", ns)
        nulls.append(int(v.get("null")) if v is not None and v.get("null") and kind in ("short", "int", "long") else None)
    data = base64.b64decode("".join(stream.text.split()))
    if len(data) % struct.calcsize(fmt):
        raise ValueError("binary table length does not fit its columns")
    return [[None if x == n or (isinstance(x, float) and math.isnan(x)) else x for x, n in zip(row, nulls)]
            for row in struct.iter_unpack(fmt, data)]


def query(adql, timeout=180):
    socket.setdefaulttimeout(timeout)
    url = BASE + "?" + urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "QUERY": adql})
    root = ET.fromstring(urllib.request.urlopen(url).read())
    ns = {"v": root.tag.split("}")[0].strip("{")}
    info = root.find(".//v:INFO[@name='QUERY_STATUS']", ns)
    if info is not None and info.get("value") == "ERROR":
        raise RuntimeError(info.text)
    names = [f.get("name") for f in root.findall(".//v:FIELD", ns)]
    rows = []
    for tr in root.findall(".//v:TABLEDATA/v:TR", ns):
        rows.append([td.text for td in tr.findall("v:TD", ns)])
    return names, rows or _binary_rows(root.find(".//v:TABLE", ns), ns)
