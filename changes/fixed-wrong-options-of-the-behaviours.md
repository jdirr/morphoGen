The bricks of a behaviour and the tests of `morphogen behaviour` name a wrong option or value
(`experiment.tension: unknown keys ['stran']`, `flow.norton: n missing`), where most of them
ended in the traceback of a `TypeError`. `--test tension:strain=0.05,component=22` takes the
component: every one of them was refused, read as a number.
