Crack fronts that go round the tough places of their plane and leave them behind as bridges
(`morphogen.fracture.front_bridges`; [theory notes](../docs/theory.md) §444), for places more than
some eight times as tough as the rest: `BridgedFrontProblem(...).solve()` follows a front of any
shape through a map or a layer of an image, and gives the load that it needs, its rise while the
crack grows until as many bridges break as are left behind, the length of the zone that they hold,
and the plane at any stage. Discs thirty times as tough as the rest, 15 % of the plane, bring it to
1.8 times its mean toughness, for 2.5 if the front had to break them all; the loads agree with those
published for rows of bridges (Bower & Ortiz 1991), and within 15 %, nothing fitted, with those
measured on an epoxy that breaks across rows of polymer rods and spheres (Mower & Argon 1995). In a
configuration, `crack_front: {bridges: true}`, and the template `homogenization_bridged_front`.
