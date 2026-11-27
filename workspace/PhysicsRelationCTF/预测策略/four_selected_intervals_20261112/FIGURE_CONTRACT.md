# Four selected forecasts with complete preceding history

Core question: How do the two frozen models represent four author-selected 96-second changes, given the preceding96 seconds of actual observations?
Panels a–d: hydrogen outlet flow96–192s; hydrogen-side stack outlet temperature1 1824–1920s; the same temperature1920–2016s; hydrogen-minus-oxygen separator level192–288s.
Each panel includes all96 preceding observations plus all96 target observations. Model forecasts are plotted only over the96 target seconds, using one frozen non-overlapping96→96 prediction per panel. History is shaded; no forecasts are refitted, shifted, smoothed, rescaled or interpolated.
Archetype: two-by-two quantitative grid, row-major a,b,c,d. Python/matplotlib.183mm width and170mm height. CTF uses a solid gray line; titles contain channel names only. English labels, shared original blue/coral/gray palette. Physical y units; y limits encompass all three series and all history. No axis breaks or concealed clipping.
Export PDF/SVG and600dpiPNG. All source values saved asCSV. One seed42 low-pass experiment; selected local examples are descriptive, not independent evidence of overall superiority. No uncertainty bands because no aggregate over runs is plotted.
Render-time alignment, source preflight, PDF text audit and collision audit are mandatory. Original paper figure and old results remain untouched.
