The measure `cells` (`analysis: [cells]` of a run, `analysis.measure`) counts the cells of a
superposition of tessellations (`superposed_tessellation`), their volumes and their neighbours. Its
labels are numbers up to 2³¹, and an array as long as the largest was asked for, 16 GiB: a run
stopped with a `MemoryError`, as that of the template `superposed_tessellation`, which now takes
4 s and 0.3 GB. The numbers of the other images do not change.
