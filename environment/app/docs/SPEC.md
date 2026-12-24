# Welds, recordings, cracks

## 1. The weld

Everything happens in one plane, the cross-section of the weld. Probes, weld and flaws are long across it, so waves
spread in two dimensions only.

```
        left probe                    cap                    right probe
     # # # # # # # # # # # #        ______        # # # # # # # # # # # #
  ================================/        \================================   scan surface
                                  \  weld  /
        left plate                 \ metal/              right plate
  ==================================\____/==================================   back wall
                                     root
```

- **x** runs along the plates, in mm. x = 0 is the middle of the first element of the left probe, the one furthest
  from the weld. x grows towards the right probe.
- **z** is the depth in mm below the scan surface of the left plate. The scan surface of the right plate can lie up to
  1.5 mm higher or deeper than that of the left one, and the plates can differ in thickness. Both surfaces are parallel.
- The cap stands out above the scan surface and the root below the back wall, both rounded, each by up to 2.5 mm. A root
  can also be hollow. Between their toes the surface of one plate goes over into that of the other.
- The plates go on beyond the probes. No echo comes back from their far ends.

The plates are steel. Longitudinal and shear waves travel through them with speeds that are the same everywhere in
both plates and within 2 % of the values in the papers. The weld metal can be up to 2 % slower. Steel consists of
grains, so the speeds also scatter from spot to spot by about a per cent, in the weld metal up to twice as much.

## 2. The recording

The channels are numbered from 0. Channels 0 to 11 belong to the left probe from left to right, channels 12 to 23 to
the right probe from left to right. A weld that could be reached from the left side only has 12 channels.

An element presses on the surface with the same pressure over its whole width when it transmits. When it receives, it
gives a voltage proportional to the velocity of the surface, normal to it and averaged over its width. The pulse is
short, about 70 % in relative bandwidth, and the same for all channels.

A case is a directory with two files.

`recording.bin` holds 16-bit signed integers, little-endian, as an array `[transmitter][receiver][sample]` in this
order, the sample running fastest. The number of samples follows from the size of the file.

`inspection.json`:

```json
{
  "sampling_rate_mhz": 40.0,
  "elements_per_probe": 12,
  "pitch_mm": 1.2,
  "element_width_mm": 0.48,
  "frequency_mhz": 3.5,
  "gap_mm": 29.0,
  "thickness_mm": [20.0, 20.0],
  "speeds_mm_per_us": {"longitudinal": 5.92, "shear": 3.24},
  "cap_mm": [18.5, 37.0],
  "root_mm": [25.5, 29.5]
}
```

| field | meaning | how good |
|---|---|---|
| `sampling_rate_mhz` | samples per microsecond | exact |
| `elements_per_probe`, `pitch_mm`, `element_width_mm` | the probes: distance of the middles of neighbouring elements, width of an element | exact |
| `frequency_mhz` | centre frequency of the pulse | exact |
| `gap_mm` | distance between the middles of the two innermost elements, `null` if there is no right probe | to 1.5 mm |
| `thickness_mm` | thickness of the left and the right plate | to 2 % and 0.25 mm |
| `speeds_mm_per_us` | from a handbook | to 2 % |
| `cap_mm` | x of the toes of the cap | to 1.3 mm |
| `root_mm` | x of the toes of the root | to 1 mm |

The papers do not say how much the scan surfaces are out of line.

## 3. The instrument

- The first sample was taken before the pulse, all transmissions alike, up to 1.1 microseconds before its middle.
- The sensitivities of the elements scatter by some 15 %, the same for transmitting and receiving. Some are weaker.
- A few channels can be dead. A few can be connected the wrong way round, which changes the sign of what they transmit and of
  what they receive. Two channels of a probe can be plugged into each other's place.
- There is electronic noise on every signal, and values that do not fit into 16 bits are cut off.

## 4. Cracks, and what is none

A **crack** is a straight, empty gap, less than 0.1 mm wide and 2.4 to 11 mm long, no more than 30 degrees from the vertical. It
lies either wholly inside the metal, with at least 3 mm between its tips and the surfaces, or it breaks one of the
surfaces, next to a toe of the cap or of the root. A weld has at most two cracks, and they are more than 2 mm apart.

No cracks, and not to be reported, are

- pores: round holes of up to 1.2 mm in diameter,
- laminations: flat gaps inside a plate, parallel to its surfaces,
- undercut: a notch of up to 0.5 mm at a toe of the cap,
- the shapes of cap and root.

## 5. The output

```json
{
  "cracks": [
    {"tips": [[29.0, 8.0], [28.0, 12.6]], "breaks": null},
    {"tips": [[30.3, 14.9]], "breaks": "back"}
  ]
}
```

- `tips`: `[x, z]` of the tips inside the metal, in any order. A crack that breaks a surface has one, any other two.
- `breaks`: `"scan"` if the crack is open to the scan surface or the cap, `"back"` if it is open to the back wall or the
  root, otherwise `null`.

A weld without cracks gives `{"cracks": []}`.

## 6. Grading

The program is run on 20 welds, each in a fresh process. A weld is right if

- the number of cracks is right,
- `breaks` is right for each of them,
- every tip is within 0.5 mm of the true one (distance in the plane).

All 20 must be right. The program has 10 minutes per weld on one core of an ordinary server and 4 GB of memory. It may
import only the standard library, numpy and scipy, may not start other processes and reads nothing but the case it is
given.
