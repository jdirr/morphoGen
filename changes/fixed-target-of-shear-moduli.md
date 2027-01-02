The cells designed for a target stiffness (`objective: target`) take targets that give the shear
moduli, such as C66 in the plane: they stopped with an IndexError. An entry given on one side of
the diagonal alone, such as C12 in the row of C11, was left out without a word.
