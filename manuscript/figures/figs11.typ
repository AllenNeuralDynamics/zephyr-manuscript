// Supplementary Fig. 11: sessions without a thermistor from every camera. Build:
// typst compile figures/figs11.typ (from manuscript/).
// Panels: layout.toml [figs11], all drawn by notebooks/manuscript_figures.py.

#import "lib.typ": assemble

// Panels that exist as figs11/<name>.svg; the rest are drawn as placeholders.
#let files = ("a",)

#let body = assemble("figs11", files: files)

#set page(width: 183mm + 6mm, height: auto, margin: (left: 4mm, rest: 2mm))
#body
