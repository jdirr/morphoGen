A strand, a wire rope and a scale-rich network of beams are written as a beam lattice
(`mg.export(part, "part.3mf", beams=True)`, `outputs.beams: true`): all their wires or beams.
They ended in a TypeError. A network with a `frame`, whose walls are not beams, is refused:
write its surface.
