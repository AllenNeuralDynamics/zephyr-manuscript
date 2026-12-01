// Supplementary Fig. 12: cross-view transfer. Build:
// typst compile figures/figs12.typ (from manuscript/). Panels: layout.toml [figs12], drawn by
// notebooks/manuscript_figures.py from the views-on-<camera> runs (configs/views).

#import "lib.typ": assemble

// Panels that exist as figs12/<name>.svg; the rest are drawn as placeholders.
#let files = ("a", "b")

#let body = assemble("figs12", files: files)

#set page(width: 183mm + 6mm, height: auto, margin: (left: 4mm, rest: 2mm))
#body
