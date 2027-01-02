The surrogates of designs are checked on whole designs (`design.train_surrogate`): the runs of one
design no longer stand in both its training and its validation, nor do the designs of one of the
`groups` given; datasets without repeated designs train as before. `design.check_surrogate` and
`design.cross_check` give the error of each descriptor against those of the mean, of an affine fit
and of the nearest design ([inverse design](../docs/design.md), [theory
notes](../docs/theory.md) §512).
