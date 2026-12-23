"""Fetch the Johnson B-V colour index of every Hipparcos star brighter than V 6.6 from NASA HEASARC
into data/raw/hipparcos_bv.txt, for tools/build_stars.py.

Run:  python tools/fetch_star_colours.py     (needs network)
"""
from heasarc import query

_, rows = query("SELECT hip_number, bv_color, vmag FROM hipparcos WHERE vmag <= 6.6 ORDER BY hip_number")
if len(rows) < 9000:
    raise SystemExit(f"only {len(rows)} rows came back; not writing the file")
with open("data/raw/hipparcos_bv.txt", "w", encoding="utf-8", newline="\n") as f:
    f.write("hip_number|bv_color|vmag\n")
    for hip, bv, v in rows:
        f.write(f"{hip}|{'' if bv is None else round(bv, 3)}|{round(v, 2)}\n")
print(len(rows), "stars;", sum(r[1] is None for r in rows), "without a colour")
