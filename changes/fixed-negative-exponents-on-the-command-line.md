Negative numbers with an exponent on the command line (`morphogen.cli`): `--strain -1e-3`,
`--point -1e-2 -1e-2` and `--direction -1e-3,0,0` are read in every version of Python. Python
3.12 and 3.13 take such a word for an option: the command stopped with "expected one argument"
for 144 of the 151 options that take numbers with Python 3.13.18, for all of them with 3.12.3;
Python 3.14 reads them. No result changes: such a command did not run, and `--strain=-1e-3`,
which every version reads, gives the same result.
