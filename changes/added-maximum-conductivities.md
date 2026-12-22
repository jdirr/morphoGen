Maximum conductivities: `max_conductivity` bounds the conductivities of a
`target_conductivity` design from above along some axes, constraints beside the targets
of the others, so that a conductor insulated across is a target along x and maxima
across (a design far below a maximum meets it, where a target counts it a miss); in
configuration files and in the interface (*At most*; `-` leaves an axis of a target
free). The insulated conductors of `examples/unit_designs.py` are posed so, the volume of
every design fixed for each ground set.
