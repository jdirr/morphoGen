A run whose name holds a dot (`name: steel_1.10`) keeps all its files. What follows the dot was taken
for the suffix of a file: the fields of every case and of every realization, the grids of DAMASK, the
flows and the loops of the actuators were written in one file, `steel_1.vti`, the last one alone being
left. So were the files of the functions `write_damask`, `ContactProblem.write` and
`CohesiveProblem.write` given such a name. The database takes the name of a run for a text too:
`morphogen db list --where 'run_name == 1.10'` lists the run `1.10` and not `1.1`, and
`run_name == 2026` the run of this name (`db list` showed every run, whatever `--where` asked).
`morphogen db remove 2026` removes the run of this name, where it took the number for that of
another run; a text that means several runs (the name of one, the number or the folder of another)
is refused.
