# Find the cracks in welds from raw ultrasound

Two steel plates are joined by a weld. On either side of the weld a row of 12 ultrasonic elements sits on
the plates. One element after the other sent a short pulse into the steel while all of them listened, and
every signal was stored as it came in. Nobody has made an image of it, and the papers that came with it are
only roughly right.

Write `/app/find_cracks.py`, a program that finds the cracks:

```
python /app/find_cracks.py CASE_DIR OUTPUT.json
```

It has to report every crack in the weld with the positions of its tips to half a millimetre, say which
surface a crack breaks, and report nothing else: not the pores, not the rough shape of the root, and no
crack in a weld that has none.

- `/app/docs/SPEC.md` describes the weld, the recordings, the output and the grading.
- `/app/examples` has three inspected welds, each with the correct output in `expected.json`.

Your program will be run on 20 other welds: thick and thin ones, plates of unequal thickness, coarse weld
metal, mixed-up cables, a weld that could be reached from one side only. Every one of them has to be right.

Use a single file, Python 3.11, and nothing but the standard library, numpy and scipy.
