// Supplementary figure: the rig and its camera views. Build:
// typst compile figures/figs1.typ (from manuscript/).
// Panel a: the rig rendering from 3d-vr-foraging (renders/figure/FIG1_overview.svg), the former Fig. 1a.

#import "lib.typ": assemble

// Panels that exist as figs1/<name>.svg; the rest are drawn as placeholders.
#let files = ("a",)

#let body = assemble("figs1", files: files)

#set page(width: 183mm + 6mm, height: auto, margin: (left: 4mm, rest: 2mm))
#body
