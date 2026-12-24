"""The welds: 20 on which the program is graded, and 3 examples."""

from weld import Probes, Weld

HIDDEN = {
    "w01_embedded": (Weld(18.0, cracks=(((0.6, 6.0), (-0.6, 11.0)),), seed=101), Probes(-14.0, 13.4)),
    "w02_root_toe": (Weld(16.0, root=(-2.6, 2.2, 1.6), cracks=(((-2.0, 13.0), (-2.5, 16.4)),), seed=102), Probes(-13.0, 14.0)),
    "w03_no_fusion": (Weld(20.0, cap=(-9.0, 9.0, 1.8), cracks=(((6.2, 8.0), (4.6, 12.6)),), pores=((-1.5, 9.0, 1.0), (0.4, 14.2, 0.8)), seed=103), Probes(-15.0, 15.0)),
    "w04_ugly_but_sound": (Weld(17.0, step=1.0, cap=(-9.0, 8.0, 2.2), root=(-2.0, 3.2, 1.8), undercut=((-9.0, "left", 0.5),), seed=104), Probes(-14.5, 14.0)),
    "w05_one_above_the_other": (Weld(22.0, cap=(-10.0, 10.0, 1.5), cracks=(((-1.0, 6.5), (-0.6, 10.0)), ((0.4, 12.6), (0.9, 17.0))), seed=105), Probes(-15.0, 15.6)),
    "w06_cap_toe": (Weld(14.0, cap=(-7.5, 7.0, 1.4), cracks=(((7.0, -0.6), (6.4, 3.6)),), seed=106), Probes(-12.5, 12.2)),
    "w07_shallow": (Weld(18.0, cracks=(((-2.2, 3.2), (-1.4, 6.4)),), seed=107), Probes(-14.0, 14.0)),
    "w08_small_in_coarse_grain": (Weld(18.0, grain=(0.8, 0.12, 2.0, 0.3), cracks=(((1.0, 9.4), (1.6, 11.8)),), seed=108), Probes(-14.0, 14.0)),
    "w09_pores_only": (Weld(19.0, cap=(-9.0, 9.0, 1.6), pores=((-1.2, 7.5, 1.1), (0.3, 8.9, 0.9), (1.5, 7.9, 1.2), (0.2, 10.8, 0.8), (-2.0, 9.6, 1.0)), seed=109), Probes(-14.5, 14.5)),
    "w10_unequal_plates": (Weld(16.0, right=19.0, step=-1.4, cap=(-8.0, 9.0, 1.2), root=(-1.6, 2.6, 0.8), cracks=(((1.7, 14.6), (2.2, 18.6)),), seed=110), Probes(-13.5, 14.5)),
    "w11_slow_weld_metal": (Weld(21.0, slower=0.02, cap=(-10.0, 10.0, 1.8), grain=(0.6, 0.12, 1.6, 0.25), cracks=(((-0.4, 12.2), (0.8, 16.8)),), seed=111), Probes(-15.5, 15.5)),
    "w12_wrong_papers": (Weld(18.72, cl=5.83, ct=3.19, cap=(-7.0, 10.0, 1.6), root=(-0.6, 3.2, 1.0), cracks=(((3.2, 6.2), (1.4, 10.6)),), seed=112), Probes(-13.0, 16.0)),
    "w13_mixed_cables": (Weld(18.0, cracks=(((-1.8, 5.8), (-2.6, 8.8)), ((1.9, 14.6), (1.6, 18.5))), seed=113), Probes(-14.0, 14.6)),
    "w14_one_side": (Weld(18.0, cap=(-7.0, 7.0, 1.4), cracks=(((-0.6, 8.0), (0.4, 12.6)),), seed=114), Probes(-10.0, None)),
    "w15_thick": (Weld(28.0, cap=(-12.0, 12.0, 2.0), root=(-2.4, 2.4, 1.4), cracks=(((-2.4, 8.4), (0.6, 18.4)),), seed=115), Probes(-18.4, 19.2, pitch=1.6, frequency=2.5)),
    "w16_thin": (Weld(10.0, cap=(-5.5, 5.5, 1.2), root=(-1.5, 1.5, 0.8), cracks=(((1.2, 7.0), (1.4, 10.4)),), seed=116), Probes(-9.5, 9.5, pitch=1.0, frequency=4.0)),
    "w17_lamination": (Weld(20.0, cap=(-9.0, 9.0, 1.6), laminations=((-22.0, -15.0, 9.4),), cracks=(((-0.5, 9.0), (0.6, 13.4)),), seed=117), Probes(-14.6, 14.6)),
    "w18_side_by_side": (Weld(21.0, cap=(-10.0, 9.0, 1.7), cracks=(((-3.6, 6.4), (-1.4, 12.0)), ((2.4, 9.0), (1.6, 13.6))), seed=118), Probes(-15.2, 14.4)),
    "w19_hollow_root": (Weld(17.0, root=(-2.4, 2.4, -0.9), cracks=(((-1.5, 13.4), (-2.2, 17.4)),), seed=119), Probes(-13.6, 13.6)),
    "w20_nothing_to_report": (Weld(20.0, step=0.6, cap=(-9.0, 9.4, 1.9), root=(-2.6, 2.0, 1.5), laminations=((12.0, 20.0, 12.0),), pores=((0.8, 10.4, 1.2),), seed=120), Probes(-14.6, 15.0)),
}

EXAMPLES = {
    "example_1": (Weld(20.0, step=0.6, cap=(-9.0, 9.0, 1.6), cracks=(((1.2, 8.0), (0.2, 12.6)),), seed=201), Probes(-14.6, 14.6)),
    "example_2": (Weld(17.0, root=(-2.2, 2.2, 1.2), cracks=(((1.6, 13.8), (2.1, 17.6)),), pores=((-1.0, 8.0, 1.0),), seed=202), Probes(-13.6, 13.8)),
    "example_3": (Weld(18.0, cap=(-8.4, 8.4, 1.8), undercut=((8.4, "right", 0.4),), seed=203), Probes(-14.0, 14.0)),
}

ALL = {**HIDDEN, **EXAMPLES}

# What is wrong with the cables and the instrument; everything else as in tests/instrument.py.
INSTRUMENTS = {
    "w02_root_toe": {"delay": 0.45, "weak": [[3, 0.3]]},
    "w03_no_fusion": {"delay": 0.9, "dead": [2]},
    "w04_ugly_but_sound": {"delay": 0.7, "noise": 1.5},
    "w05_one_above_the_other": {"dead": [15], "clip": 0.6},
    "w06_cap_toe": {"delay": 0.35},
    "w08_small_in_coarse_grain": {"noise": 1.5},
    "w09_pores_only": {"delay": 0.8},
    "w10_unequal_plates": {"delay": 0.55, "inverted": [14]},
    "w12_wrong_papers": {"delay": 1.05, "rate": 50.0},
    "w13_mixed_cables": {"swapped": [[2, 6]], "inverted": [9, 17], "dead": [20]},
    "w15_thick": {"rate": 25.0},
    "w16_thin": {"rate": 50.0, "delay": 0.5},
    "w17_lamination": {"noise": 1.5, "weak": [[20, 0.4]]},
    "w18_side_by_side": {"delay": 0.75},
    "w19_hollow_root": {"clip": 0.4},
    "example_2": {"inverted": [5], "delay": 0.8},
    "example_3": {"dead": [18]},
}
