The continuous integration runs the tests in parts side by side (`pytest --shard K/N`, whole
files dealt by what they take), the longest files first, and those of the structure in a job
of their own that answers in a few minutes. Two weekly jobs run the tests that no workflow
ran, for want of their packages: VTK, GUDHI, JAX, TomoJAX, Microgen, lib3mf, OpenCascade and
FEniCSx. `python tools/refresh.py` writes again the files that follow the code: the list of
the public interface, the map, the page of the gallery, the imports of the recipe of
conda-forge.
