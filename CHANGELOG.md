# Changelog

## 1.3.0

- Star colours: `stars.find("Betelgeuse").color_index` gives the measured B-V colour index from the Hipparcos catalogue.
  About -0.3 is blue-white, 0.6 is like the Sun, 1.5 and up is orange-red. 9,824 of the 9,827 stars have one; it is
  `None` for the rest and for star clusters. Star places, brightness and names have not changed.
- `/api/star` also returns `color_index`.

## 1.2.1

- Now on PyPI: `pip install alif-ephemeris`. The README says so. No change to the code or the results.

## 1.2.0

- New house systems, each built from its author's published definition: Pullen sinusoidal ratio (`Q`), Sunshine (`I`, `i`,
  Makransky) and APC (`Y`, Sunshine's construction on the Ascendant's daily circle). The system the earlier notes called
  the Pullen ratio (`L`) is Pullen's sinusoidal delta and is now named that. All agree with the reference to a few
  arcseconds. Savard-A is not built yet.
- New sidereal mode 36 (E. Wilhelm: the galactic centre in the middle of Mula, by equatorial longitude); about 21
  arcseconds from the reference.
- `houses_armc` and `houses_armc_ex2` take the Sun's declination for the Sunshine systems.

## 1.1.0

Speed
- Planet positions with speed, houses, azimuth and altitude, sidereal time, fixed stars and the ayanamsa now run at about the
  same speed as Swiss Ephemeris once warm (4 to 8 microseconds a call). `python tools/bench_speed.py` prints the comparison.
- Rise and set searches take about 130 microseconds (they took 45 milliseconds).
- Optional compiled helper for Placidus houses (`tools/build_core.bat` on Windows); plain Python is used without it.
- Loading the ephemeris no longer reads the whole data file into memory (540 MB down to about 100 MB with Python and numpy).

Data
- Compact ephemeris files (`tools/make_compact.py`, `alif_ephemeris.compact`): about a fifth of the size, expanded once into
  ordinary JPL files; positions change by under 0.0004 arcsecond (0.02 arcsecond for the true node).
- Range packs cut straight from DE441 (`tools/make_range_pack.py`) cover the years -1000 to 3200 beyond DE440.

Swiss-style interface
- New: heliacal events and the limiting magnitude (simple classical model), `csroundsec`, the model and tidal constants.
- New: Saros series and member numbers for solar and lunar eclipses; nodes and apsides of the Moon; Koch and Munkasey
  co-ascendants and the polar ascendant in every house result; sidereal modes 30 to 33 and 39.
- Fixed: `cotrans` and `cotrans_sp` had the opposite sign to the reference; the Midheaven for Regiomontanus, Campanus and
  Topocentric houses; eclipse result shapes, flags and timing entries; star labels and traditional names.

Not built yet: the house system Savard-A; the hypothetical body Nibiru; a fuller heliacal model. See docs/SWISS_COMPATIBILITY.md.
