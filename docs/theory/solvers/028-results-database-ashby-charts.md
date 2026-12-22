# 28. Results database and Ashby charts (`results`)

Every run can be recorded in a database (one SQLite file, `outputs.database` or
`morphogen db add`): its configuration flattened into dotted keys
(`model.type`, `homogenization.materials.1.young`...) and one record per realization
with its measures, apparent properties and normalized values. Records are selected by
conditions on any key (`==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`, `~` for glob
patterns).

Normalized Ashby charts place the records in the plane (relative density, relative
property) on logarithmic axes, one family per value of a key (the model by default).
Families have their own colour (three validated categorical colours, the others folded
into a grey "Other", markers as a second encoding), their convex hull as an envelope,
and the guides $P/P_s = \varphi^n$ of cellular solids: $n = 1$ for stretching-dominated
architectures (the rule of mixtures), $n = 2$ for bending-dominated open-cell foams,
$n = 3/2$ for closed cells (Gibson & Ashby 1997; Deshpande, Ashby & Fleck 2001).
