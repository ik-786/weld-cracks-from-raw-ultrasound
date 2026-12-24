# weld-cracks-from-raw-ultrasound

[![CI](https://github.com/ik-786/weld-cracks-from-raw-ultrasound/actions/workflows/ci.yml/badge.svg)](https://github.com/ik-786/weld-cracks-from-raw-ultrasound/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-blue) ![format](https://img.shields.io/badge/format-Terminal--Bench%20%2F%20Harbor-lightgrey) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

**24 ultrasonic elements, every signal between them, and a weld that may hold a crack. Write a program that finds the tips of every crack to half a millimetre and reports nothing else.**

An agent benchmark task in the [Terminal-Bench](https://www.tbench.ai/) / Harbor format, from mechanical
engineering. This is how the welds of pipelines, bridges and pressure vessels are inspected: an element sends a
short pulse into the steel, all elements listen, then the next one fires. Normally software turns the recording into
an image and an inspector judges it. Here the agent gets the raw recording, papers that are only roughly right, and
three examples. Its program is then run on 20 welds it has never seen, and all 20 have to be right.

![Waves from one element run through a weld with a crack](docs/waves.gif)

Two kinds of waves leave the element, turn into each other at every surface, and fill the weld with echoes. In this
weld about 2 % of the recorded energy comes from the crack.

**What an agent made of it.** A frontier model (Opus 5.6, a fresh session with the task, the specification and the
three examples, nothing else) worked on it for 3 hours and 54 minutes and scored 0: 9 of the 20 welds were right, 11
wrong. It went about it seriously. It wrote its own spectral element program to simulate welds for practice, and its
1,800 lines fit a wave model of the whole weld to the recording. All three examples came out right, within 0.14 mm. On
the hidden welds it reported a crack in each of the three that have none, put three cracks 2.7 to 4.7 mm away from
where they are, missed the one that is open to the cap, and got four others wrong by a false second crack or by up to
a millimetre. Its own report said that it did not believe the program was right on all of them.

## Why it is hard

- **The usual image is not enough.** With 12 elements per side, 1.3 shear wavelengths apart, every echo is smeared into
  ghosts, and the brightest spots are often the toes of the root. The picture below is what total focusing makes of
  three of the recordings, with the cracks and pores drawn in blue where they really are.
- **Nothing is where the papers say.** The distance between the probes is known to 1.5 mm, the echoes only make sense
  if it is right to a fifth of that. How much the two plates are out of line is not written down at all. Speeds,
  thickness and the start of the recording are off as well. All of it has to come out of the same recording.
- **The instrument has its faults.** Dead channels, cables plugged into each other's place, reversed wires, weak
  elements, signals that are cut off.
- **Not every echo is a crack.** Root, cap, undercut, pores and laminations echo too. In one weld the second echo of
  a lamination looks like a back wall that is 6 % closer.
- **Three examples** are too few to fit a model of any size to. What is needed is the physics.

![What the usual method makes of three recordings](docs/usual_image.png)

## The welds

| weld | what is special about it |
|---|---|
| `w01_embedded` | one crack in the middle of the metal |
| `w02_root_toe` | a crack that starts at the toe of the root |
| `w03_no_fusion` | a crack where weld and plate did not join, two pores in front of it |
| `w04_ugly_but_sound` | big cap, big root, undercut, plates 1 mm out of line, no crack |
| `w05_one_above_the_other` | two cracks, one above the other |
| `w06_cap_toe` | a crack open to the scan surface, 14 mm plates |
| `w07_shallow` | a crack 3 mm below the scan surface |
| `w08_small_in_coarse_grain` | a crack of 2.5 mm in coarse weld metal |
| `w09_pores_only` | five pores in a cluster, no crack |
| `w10_unequal_plates` | 16 and 19 mm thick, 1.4 mm out of line, crack at the root |
| `w11_slow_weld_metal` | waves are 2 % slower in the weld |
| `w12_wrong_papers` | another steel, everything in the papers is off |
| `w13_mixed_cables` | two cracks; one dead, two exchanged, two reversed channels |
| `w14_one_side` | only one probe |
| `w15_thick` | 28 mm plates, 2.5 MHz, a crack of 10 mm |
| `w16_thin` | 10 mm plates, 4 MHz, crack at the root |
| `w17_lamination` | a lamination under one probe, and a crack |
| `w18_side_by_side` | two cracks side by side, each in the way of one probe |
| `w19_hollow_root` | a root that is hollow, a crack beside it |
| `w20_nothing_to_report` | a lamination and a pore, no crack |

A weld is right if the number of cracks is right, each is said to break the right surface or none, and every tip is
within 0.5 mm. [`SPEC.md`](environment/app/docs/SPEC.md) tells the agent all of this.

## Where the recordings come from

[`simulation/`](simulation) solves the equations of elastic waves in the cross-section of the weld with finite
differences (velocity and stress on a staggered grid, fourth order in space, one-sided differences at the surfaces),
one shot per element. The steel has grains, the weld metal coarser ones. Cracks, pores and laminations are voids. So
the truth is an input and known exactly. [`tests/instrument.py`](tests/instrument.py) then makes a recording of it:
delay, sensitivities, faulty channels, noise, 16-bit numbers.

The simulation is checked against theory that has nothing in common with it
([`dev/check_theory.py`](dev/check_theory.py), repeated in CI). No number is fitted:

| | simulation / theory |
|---|---|
| speed of the surface wave | 1.001 |
| echo of the back wall | 1.003 |
| echo of a crack, upright | 0.989 |
| echo of a crack, leaning by 13 degrees | 0.982 |
| echo of a crack, leaning by 19 degrees | 0.977 |

![The echo of a crack: simulation, theory, difference](docs/theory.png)

## The reference solution

[`solution/find_cracks.py`](solution/find_cracks.py) needs numpy only and about a minute per weld.

1. It finds out what is wrong with the channels from the surface wave, and measures delay, speeds, thickness and the
   shape of the pulse from echoes that depend only on the distance of two elements.
2. It places the second probe with the wave that runs straight across the weld and the reflections of the back wall.
3. It removes from the recording what plates without a weld would give.
4. A matched filter looks for short pieces of crack at every place and in every direction.
5. From the best pieces it climbs to the whole crack with the complete echo of a crack: both kinds of waves, straight
   and by the back wall, the opening of the crack from an integral equation, all phases right.
6. What it has found is subtracted, and the search goes on. Pieces of root and pores are found the same way and are
   told from cracks by their size and direction.

![How far the reference's tips are off](docs/accuracy.svg)

## Is it fair?

- **Every recording determines its cracks.** [`dev/check_solvable.py`](dev/check_solvable.py) holds each tip 0.5 mm away
  from the truth, in eight directions, and fits everything else again. The fit always gets worse by at least 4.3
  standard deviations. The strongest thing that looks like a crack and is none explains half as much of the recording
  as the weakest crack.
- **The specification names every kind of flaw and fault** that occurs, and how far the papers can be off.
- **The reference does not contain the simulation.** It works with rays and an integral equation, not with finite
  differences, so it finds the cracks because the physics is right and not because it undoes the program that made the
  recordings.

## Validation

The reference scores 1, an empty submission 0. 16 wrong programs, each of them the reference with one edit
([`validation/wrong_solutions.py`](validation/wrong_solutions.py)), all score 0. CI runs every one of them on every
weld:

| program | what it misses | welds it gets wrong |
|---|---|---|
| `cables_trusted` | Takes it for granted that every channel is plugged into its own place. | 1 (w13) |
| `polarity_ignored` | Corrects the sensitivities, but does not notice channels with reversed wires. | 2 (w10, w13) |
| `dead_channels_kept` | Does not notice channels that record nothing but noise. | 2 (w03, w13) |
| `thickness_from_the_papers` | Works with the thickness in the papers. | 9 |
| `lamination_for_back_wall` | Looks for the back wall in a wider range than the papers allow and finds the second echo of a lamination. | 1 (w17) |
| `gap_from_the_papers` | Puts the right probe where the papers say. | 10 |
| `surfaces_in_line` | Measures the distance of the probes, but assumes that the two plates lie at the same height. | 1 (w10) |
| `step_upside_down` | Puts the elements of the right probe higher where its plate lies deeper. | 2 (w04, w10) |
| `first_place_taken` | Takes the place of the right probe that fits the back wall best, although others fit nearly as well. | 1 (w11) |
| `back_wall_ignored` | Leaves out the waves that reach a crack by the back wall. | 14 |
| `no_mode_conversion` | Forgets that a wave changes its kind when the back wall reflects it. | 6 |
| `plates_left_in` | Subtracts the echoes common to all pairs, but leaves the back wall across the weld in the recording. | 17 |
| `one_crack_per_weld` | Stops after the strongest thing it finds. | 3 (w05, w13, w18) |
| `every_echo_a_crack` | Reports pores and pieces of the root as cracks. | 14 |
| `ghosts_reported` | Reports a second crack where the first one is not quite what the model of a crack says. | 1 (w13) |
| `always_two_tips` | Reports the mouth of a crack in the back wall as a second tip. | 5 |

## Layout

```text
instruction.md                  the task statement the agent sees
task.toml                       metadata and limits
environment/Dockerfile          python:3.11-slim with numpy and scipy; makes the examples in a first stage
environment/app/docs/SPEC.md    welds, recordings, flaws, output, grading
environment/build/              the three examples as simulated, and the instrument (not in the final image)
solution/find_cracks.py         reference solution (oracle)
tests/clean/, welds.json        the 20 welds as simulated; cracks, papers and faults of the instrument
tests/instrument.py             makes the recording
tests/check.py                  compares an answer with the truth
tests/test_outputs.py           runs and grades
tests/sandbox.py                the case, the standard library, numpy and scipy, nothing else
simulation/                     wave program (C and Python), the welds, and the script that simulates them
validation/wrong_solutions.py   the wrong programs, as exact edits of the reference
dev/                            checks against theory and for solvability, figures
scripts/run_local.py            runs the task and the matrix without Docker
```

## Running it

With Docker:

```bash
docker build -t task-env environment
# reference solution, expect 1 (about ten minutes on two cores)
docker run --rm -v "$PWD/tests:/tests" -v "$PWD/solution:/solution" task-env \
  bash -c "bash /solution/solve.sh && bash /tests/test.sh; cat /logs/verifier/reward.txt"
# no program, expect 0
docker run --rm -v "$PWD/tests:/tests" task-env bash -c "bash /tests/test.sh; cat /logs/verifier/reward.txt"
```

Without Docker (Python 3.11, numpy, pytest), from the repository root:

```bash
python scripts/run_local.py --oracle
python scripts/run_local.py --solution my_program.py
python scripts/run_local.py --matrix --welds w05 w13       # which wrong program fails on these welds
python environment/build/make_examples.py /tmp/examples    # the three examples the agent gets
python simulation/make_welds.py --check w01                # simulate a weld again and compare (needs gcc)
python dev/check_solvable.py                               # the fairness check
```

## Notes

- The truth is public in this repository, so the task suits demonstration and agent development, not
  contamination-free evaluation. For a private benchmark, change the welds in `simulation/welds.py` and run
  `simulation/make_welds.py`; a weld takes about a minute on two cores, and `dev/check_solvable.py` tells whether the new
  recordings still determine everything.
- Real welds are three-dimensional and probes sit on wedges or in water. The task keeps to one plane and contact
  probes, so that the physics can be stated completely on one page.

## Related

- [centimetre-gps-from-raw-samples](https://github.com/ik-786/centimetre-gps-from-raw-samples): the vector between two
  GPS antennas from raw radio samples.
- [unknown-cpu-from-bus-captures](https://github.com/ik-786/unknown-cpu-from-bus-captures): emulate a processor without a
  manual from recordings of its pins.
- [building-modal-identification](https://github.com/ik-786/building-modal-identification): the vibration modes of a
  building from ambient vibration.

## License

MIT
