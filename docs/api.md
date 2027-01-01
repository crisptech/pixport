# Python API

`pixport.read`, `write` and `formats` are shown in the [README](../README.md#use). `pixport.formats()` returns `{"cr3": {"name": "Canon RAW 3 (CR3)", "read": True, "write": False}, ...}`.

## Colours

`pixport.colour` holds the maths of a colour picker, and `pixport.colour.names` 32,502 named colours:

```python
from pixport import colour
from pixport.colour import names

colour.formats((194, 65, 12))        # {"rgb": "194, 65, 12", "hex": "#C2410C", "hsv": "(17.5°, 93.8%, 76.1%)", ...,
                                     #  "css_hsl": "hsl(17, 88%, 40%)", "argb": "#FFC2410C", "glsl": "vec3(0.761, 0.255, 0.047)"}
colour.parse("hsl(17, 88%, 40%)")    # (192, 63, 12); any of the nine formats, #RGB, #AARRGGBB, rgba()
colour.harmonies((194, 65, 12))      # [("Complementary", [("+180°", (12, 141, 194))]), ("Analogous", ...), ...]
a, b = (0, 0, 0), (255, 255, 255)
colour.delta_e(colour.lab(a), colour.lab(b))   # CIEDE2000
colour.contrast(a, b)                # WCAG 2 contrast ratio, 1 to 21
names.nearest((194, 65, 12))         # Named(name="Mahogany", hex="#C04000", source="names", delta_e=1.39)
names.search("teal")                 # (matches, how many in all); "#fade" finds names and codes alike
```

The nine formats are RGB, HEX, HSV, HSL, CMYK, CSS `rgb()`, CSS `hsl()`, Android ARGB and GLSL `vec3`. Every number is worked out in exact fractions and rounded half up once, so a string is the same everywhere. The nearest name is perceptual (CIEDE2000, checked against Sharma, Wu and Dalal's published test data), found in under a millisecond. The names come from CSS, the xkcd colour survey (CC0) and meodai's color-names (MIT); see `pixport/colour/NAMES-LICENSES.txt`.

## Painting on layers

Needs pixport-native. `pixport.paint.Canvas` is the part a photo editor is built on: layers, groups, masks, clipping, adjustments, every one of Photoshop's blend modes, brush strokes and undo, at 8, 16 or 32 bits a channel. It shows any part of the picture at any size and mixes only what changed, from the very pixels that are saved.

```python
import numpy as np
from pixport.paint import Canvas

pixels = np.full((3000, 4000, 4), 30000, np.uint16)
screen = np.zeros((1500, 2000, 4), np.uint8)

c = Canvas(4000, 3000, bits=16)
photo = c.add("pixels", name="Photo")
c.put(photo, 0, 0, pixels)                 # rows x columns x 4, uint16
c.step("Brush")                            # what follows is one step to undo
c.stroke(photo, 60, (1.0, 0.0, 0.0))
c.stroke_to([(100, 100, 1.0), (400, 160, 1.0)])  # x, y, pressure; leans=(0.5, 0) for a pen that leans to the right
c.stroke_end()
c.show(1, 0, 0, screen)                    # half size, into a Qt ARGB32_Premultiplied image
```

## Filters, selections and following

Needs pixport-native. `pixport.filters` has the filters and selections that go with it, on the same arrays (rows x columns x 4: uint8, uint16 or float32), and `pixport.retouch` fills gaps and pushes pixels about:

```python
import numpy as np
from pixport import filters, retouch

pixels = np.full((300, 400, 4), 30000, np.uint16)
gap = np.zeros((300, 400), bool)
gap[100:130, 100:130] = True               # what was removed

soft = filters.gaussian(pixels, sigma=3)
sky = filters.flood(pixels, 120, 40, tolerance=24)       # a mask, 0 to 1
sky = filters.refine_edge(pixels, filters.grow(sky, 2), radius=8)
clean = retouch.fill_gap(pixels, gap)
```

`pixport.follow` finds corners in a grey picture and follows them into the next one, as for holding a shaky video still:

```python
import numpy as np
from pixport.follow import Pyramid

one = (np.random.default_rng(0).random((200, 200)) * 255).astype(np.float32)
two = np.roll(one, 2, axis=1)              # the next picture

was, now = Pyramid(one), Pyramid(two)                     # float32, rows x columns, 0 to 255
at = was.corners()                                       # n x 2: x, y
to, found = was.follow(now, at)
```

`filters.margin(name, settings)` says how many pixels round a part a filter needs, so a large picture can be done in parts.
