// Supplementary Fig. 3: animal and rig as sources of score differences. Build:
// typst compile figures/figs3.typ (from manuscript/).
// Panels: layout.toml [figs3], all drawn by notebooks/manuscript_figures.py.

#import "lib.typ": assemble

// Panels that exist as figs3/<name>.svg; the rest are drawn as placeholders.
#let files = ("a",)

#let body = assemble("figs3", files: files)

#set page(width: 89mm + 6mm, height: auto, margin: (left: 4mm, rest: 2mm))
#body
