# Reference encoding record before reply extraction

After committing PROSPECTIVE.md and before extracting any replies or scoring predictions, we checked the mask headers, colour palettes, dimensions and polygon schema. The 80 A12 files are categorical RGB masks. All contain black (0,0,0). In 67 files the other colour is (84,105,77) and in 13 files it is (191,156,138). Read either nonblack class as crack. A grayscale cutoff would discard one class. This is the alternative-encoding rule in the protocol. No photos were removed for colour, crack extent or model performance. All 80 files pass the palette assertion. Five repeat photographs are removed by the RGB-only screen.

Airport JPEG masks have range 0–255 or 0–0. Brazilian PNG masks use black and white. Xu has 2,775 class-1 polygons with at least three vertices. The other readout rules are unchanged. The photo screen kept 2,251, 75, 988 and 2,234 images, respectively, in the survey order airport, a12, xu, brazil.
