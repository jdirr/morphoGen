`read_gcode` cuts a wall deposited in one continuous spiral into its turns, one layer each
(`morphogen.io.gcode.spiral_turns`; §364): it returned a path at as many heights as points as so
many layers without a move. Each layer now has the `heights` of its points.
