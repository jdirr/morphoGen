"""The analysis of a part by subdomains (morphogen.structures.domains): its partition, the
adaptive multipreconditioned FETI, the ranks of a cluster."""

import json
import queue
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest
import scipy.sparse as sp

from morphogen import cli, parallel
from morphogen.config import ConfigError
from morphogen.homogenization import Material
from morphogen.structures import Domains, StructuralProblem, domains, run_on_ranks
from morphogen.structures.run import load_structure_config

BAR = [
    {"type": "fixed", "plane": {"x": "min"}},
    {"type": "pressure", "value": 2.0, "plane": {"z": "max"}},
    {"type": "displacement", "value": {"y": 0.001}, "plane": {"x": "max"}},
    {"type": "gravity", "value": [0, 0, -9810.0]},
]


@pytest.fixture(scope="module")
def bar(tmp_path_factory):
    pytest.importorskip("gmsh")
    from morphogen.io.cad import mesh_cad, read_cad, shape_step

    path = tmp_path_factory.mktemp("bar") / "bar.step"
    shape_step(path, {"box": [20, 6, 6], "holes": [{"center": [8, 3], "radius": 1.2, "axis": "z"}]})
    return mesh_cad(read_cad(path), size=1.8, order=2)


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    pytest.importorskip("gmsh")
    from morphogen.io.cad import mesh_cad, read_cad, shape_step

    path = tmp_path_factory.mktemp("small") / "small.step"
    shape_step(path, {"box": [12, 4, 4]})
    return mesh_cad(read_cad(path), size=1.8)


@pytest.fixture(scope="module")
def grains(tmp_path_factory):
    pytest.importorskip("gmsh")
    from morphogen.homogenization.localization import Polycrystal
    from morphogen.io.cad import mesh_cad, read_cad, shape_step
    from morphogen.mesh.grains import grain_mesh
    from morphogen.structures import GrainProblem, part_grains

    alloy = Polycrystal(Material.cubic(259.6e3, 179.0e3, 109.6e3))
    path = tmp_path_factory.mktemp("grains") / "box.step"
    shape_step(path, {"box": [10, 5, 5]})
    part = mesh_cad(read_cad(path), size=2.0)
    found = part_grains(part, 2.2, polycrystal=alloy, seed=1)
    mesh = grain_mesh(part, found, per_diameter=3.0, order=1)
    return GrainProblem(mesh, alloy, BAR[:2])


def steel():
    return Material(young=200e3, poisson=0.3, density=7.8e-9)


# -- the partition -------------------------------------------------------------------------


def test_the_subdomains_are_even_and_hold_together(bar):
    mesh = bar.mesh
    a, b = domains._face_pairs(mesh.elements)
    for count in (1, 2, 7, 16):
        parts = domains.partition(mesh, count)
        sizes = np.bincount(parts)
        assert len(sizes) == count and sizes.max() <= 1.15 * sizes.mean()
        assert domains._pieces(parts, a, b).max() + 1 == count  # each in one piece
    # compact: fewer faces between them than slices of the same number across the bar
    parts = domains.partition(mesh, 16)
    x = mesh.nodes[mesh.elements[:, :4]].mean(axis=1)[:, 0]
    slices = np.argsort(np.argsort(x)) * 16 // len(x)
    assert (parts[a] != parts[b]).sum() < 0.6 * (slices[a] != slices[b]).sum()
    with pytest.raises(ValueError, match="subdomains"):
        domains.partition(mesh, 0)


def test_the_faces_between_elements_against_the_definition(bar):
    elements = bar.mesh.elements[:200, :4]
    a, b = domains._face_pairs(elements)
    found = {tuple(sorted(p)) for p in zip(a.tolist(), b.tolist(), strict=True)}
    sets = [set(e) for e in elements.tolist()]
    expected = {(i, j) for i in range(200) for j in range(i) if len(sets[i] & sets[j]) == 3}
    assert found == {tuple(sorted(p)) for p in expected}


def test_a_grain_is_whole_in_a_subdomain(grains):
    parts = domains.partition(grains.mesh, 4, grains.regions, whole=True)
    owners = {(r, p) for r, p in zip(grains.regions.tolist(), parts.tolist(), strict=True)}
    assert len(owners) == len(np.unique(grains.regions))
    # grains larger than half a subdomain are cut
    count = 2 * len(np.unique(grains.regions))
    parts = domains.partition(grains.mesh, count, grains.regions, whole=True)
    sizes = np.bincount(parts)
    assert len(sizes) >= count and sizes.max() < 2.0 * grains.mesh.n_elements / count


def test_the_separators_are_the_smallest():
    """Against the size of a largest matching (Kőnig's theorem)."""
    from scipy.sparse.csgraph import maximum_bipartite_matching

    rng = np.random.default_rng(0)
    n = 150
    for _ in range(10):
        x = rng.random((n, 3))
        graph = sp.csr_matrix(((x[:, None] - x[None]) ** 2).sum(axis=-1) < 0.06)
        side = (x[:, 0] > 0.5).astype(np.int64)
        chosen = np.zeros(n, dtype=bool)
        work = [np.empty(n, dtype=np.int64) for _ in range(3)]
        count = domains._separator(graph.indptr, graph.indices, np.arange(n),
                                   np.ones(n, dtype=np.int64), 1, side, *work, chosen)  # fmt: skip
        left, right = np.flatnonzero(side == 0), np.flatnonzero(side == 1)
        match = maximum_bipartite_matching(graph[left][:, right], perm_type="column")
        assert count == chosen.sum() == (match >= 0).sum()
        assert graph[left[~chosen[left]]][:, right[~chosen[right]]].nnz == 0
        order = domains._dissection(graph.indptr, graph.indices, x)
        assert np.array_equal(np.sort(order), np.arange(n))


# -- the solver ----------------------------------------------------------------------------


@pytest.mark.parametrize("directions", domains.DIRECTIONS)
def test_the_solution_is_that_of_the_whole_mesh(bar, directions):
    problem = StructuralProblem(bar, steel(), BAR)
    whole = problem.solve(solver="direct", local=False)
    parts = problem.solve(solver=Domains(count=7, directions=directions), local=False)
    scale = np.abs(whole.displacement).max()
    assert np.abs(parts.displacement - whole.displacement).max() < 1e-9 * scale
    assert np.allclose(parts.stress, whole.stress, atol=1e-7 * np.abs(whole.stress).max())
    assert parts.strain_energy == pytest.approx(whole.strain_energy, rel=1e-9)
    assert parts.compliance == pytest.approx(whole.compliance, rel=1e-9)
    for name, force in whole.reactions.items():
        assert np.allclose(parts.reactions[name], force, atol=1e-6)
    info = parts.info
    assert info["domains"] == 7 and info["residual"] <= 1e-10
    # the residual reported is that of the assembled problem
    values, _ = problem.prescribed()
    free = np.isnan(values)
    loads = problem.load_vector()[0]
    k, u = problem.stiffness(), parts.displacement.ravel()
    start = loads - k @ np.where(free, 0.0, values)
    left = (loads - k @ u)[free]
    assert np.linalg.norm(left) <= 3e-10 * np.linalg.norm(start[free])


def test_the_rigid_motions_of_the_subdomains(small):
    """The subdomains away from the conditions float: six motions each; one held by a plane
    in one direction keeps three."""
    conditions = [
        {"type": "displacement", "value": {"x": 0.0}, "plane": {"x": "min"}},
        {"type": "displacement", "value": {"y": 0.0}, "plane": {"y": "min"}},
        {"type": "displacement", "value": {"z": 0.0}, "plane": {"z": "min"}},
        {"type": "traction", "value": [10.0, 0, 0], "plane": {"x": "max"}},
    ]
    problem = StructuralProblem(small, steel(), conditions)
    result = problem.solve(solver=Domains(count=5), local=False)
    whole = problem.solve(solver="direct", local=False)
    scale = np.abs(whole.displacement).max()
    assert np.abs(result.displacement - whole.displacement).max() < 1e-9 * scale
    assert 0 < result.info["coarse"] <= 6 * 4
    values, _ = problem.prescribed()
    held = ~np.isnan(values)
    parts = domains.partition(problem.mesh, 5)
    pieces, *_ = domains._cut(problem, held, values, np.zeros(problem.n_dofs), parts)
    for piece in pieces:
        sub = domains._Subdomain(piece)
        assert sub.kernel.shape[1] == len(np.flatnonzero(
            np.linalg.eigvalsh(sub.k[sub.free][:, sub.free].toarray()) < 1e-6 * 200e3)
        )  # fmt: skip
        assert np.abs(sub.k @ sub.kernel)[sub.free].max(initial=0.0) < 1e-6


def test_the_generalized_inverse_of_a_floating_subdomain(bar):
    problem = StructuralProblem(bar, steel(), BAR)
    values, _ = problem.prescribed()
    parts = domains.partition(problem.mesh, 6)
    pieces, *_ = domains._cut(problem, ~np.isnan(values), values, np.zeros(problem.n_dofs), parts)
    sub = next(s for s in map(domains._Subdomain, pieces) if s.kernel.shape[1] == 6)
    sub.factorize()
    x = np.random.default_rng(0).normal(size=(len(sub.piece.held), 2))
    f = sub.k @ x
    assert np.abs(sub.k @ sub.inverse(f) - f).max() < 1e-9 * np.abs(f).max()
    # the Schur complement: the energy of the least displacements inside
    v = x[sub.border, 0]
    u = np.zeros(len(x))
    u[sub.border], u[sub.inner] = v, sub.extend(v)
    forces = sub.k @ u
    assert np.abs(forces[sub.inner]).max() < 1e-8 * np.abs(forces).max()
    assert np.allclose(forces[sub.border], sub.schur(v), atol=1e-8 * np.abs(forces).max())


def test_the_iterations_do_not_grow_with_the_subdomains(bar):
    problem = StructuralProblem(bar, steel(), BAR)

    def iterations(count):
        return problem.solve(solver=Domains(count=count), tolerance=1e-8,
                             local=False).info["iterations"]  # fmt: skip

    few, many = iterations(6), iterations(24)
    assert many < 1.6 * few


class _Contrast(StructuralProblem):
    """Cubes of a stiff material and one ten thousand times softer, in a checkerboard that
    the subdomains do not follow."""

    jumps = False

    @property
    def regions(self):
        x = self.mesh.nodes[self.mesh.elements[:, :4]].mean(axis=1)
        return np.ascontiguousarray(np.floor(x / 2.0).sum(axis=1) % 2, dtype=np.int64)

    def region_stiffnesses(self):
        k = super().region_stiffnesses()[0]
        return np.stack([k, 1e-4 * k])


def test_several_directions_where_the_subdomains_are_heterogeneous(bar, monkeypatch):
    problem = _Contrast(bar, steel(), BAR[:2])
    cut = domains.partition(bar.mesh, 8)
    monkeypatch.setattr(domains, "partition", lambda *a, **k: cut)
    whole = problem.solve(solver="direct", local=False)
    runs = {how: problem.solve(solver=Domains(count=8, directions=how), tolerance=1e-9,
                               local=False) for how in domains.DIRECTIONS}  # fmt: skip
    scale = np.abs(whole.displacement).max()
    for result in runs.values():
        assert np.abs(result.displacement - whole.displacement).max() < 1e-6 * scale
        assert result.info["residual"] <= 1e-9
    count = {how: r.info["iterations"] for how, r in runs.items()}
    assert count["all"] < 0.6 * count["single"]
    assert count["all"] <= count["adaptive"] <= count["single"]
    assert set(runs["single"].info["directions"]) == {1}
    assert max(runs["all"].info["directions"]) == 8
    # neighbours together: no more directions than groups
    grouped = problem.solve(solver=Domains(count=8, directions="all", groups=3), local=False)
    assert max(grouped.info["directions"]) == 3


def test_a_part_grain_by_grain(grains):
    whole = grains.solve(solver="direct")
    parts = grains.solve(solver="feti")
    scale = np.abs(whole.displacement).max()
    assert np.abs(parts.displacement - whole.displacement).max() < 1e-9 * scale
    parts = grains.solve(solver=Domains(count=6, threads=2))
    assert np.abs(parts.displacement - whole.displacement).max() < 1e-9 * scale


def test_no_loads_and_errors(bar):
    problem = StructuralProblem(bar, steel(), BAR[:1])
    result = problem.solve(solver=Domains(count=3), local=False)
    assert not result.displacement.any() and result.info["iterations"] == 0
    with pytest.raises(ValueError, match="name of a solver"):
        problem.solve(solver=3)
    for bad in ({"count": 0}, {"directions": "both"}, {"threshold": 0.0}, {"groups": 1.5}):
        with pytest.raises(ValueError, match="Domains"):
            Domains(**bad)


def test_the_factors_are_dropped_by_the_threads_that_made_them(small, monkeypatch):
    """SuperLU loses the memory of the factors that another thread drops: that of each
    analysis would never come back."""
    made, dropped, factors = [], [], domains._factors

    class Factors:
        def __init__(self, matrix):
            self.lu, self.thread = factors(matrix), threading.get_ident()
            made.append(self.thread)

        def solve(self, x):
            return self.lu.solve(x)

        def __del__(self):
            dropped.append((self.thread, threading.get_ident()))

    monkeypatch.setattr(domains, "_factors", Factors)
    problem = StructuralProblem(small, steel(), BAR[:2])
    problem.solve(solver=Domains(count=6, threads=3), local=False)
    assert len(made) == len(dropped) == 12 and threading.get_ident() not in made
    assert all(a == b for a, b in dropped)

    # an analysis that fails, too
    def fails(self):
        raise RuntimeError("stopped")

    monkeypatch.setattr(domains._Feti, "solve", fails)
    with pytest.raises(RuntimeError, match="stopped"):
        problem.solve(solver=Domains(count=6, threads=3), local=False)
    assert len(made) == len(dropped) == 24 and all(a == b for a, b in dropped)


# -- the ranks -----------------------------------------------------------------------------


class _Rank:
    """The calls of mpi4py that the solver makes, between threads."""

    def __init__(self, rank, size, boxes, wall, board):
        self.rank, self.size, self.boxes, self.wall, self.board = rank, size, boxes, wall, board

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size

    def allgather(self, x):
        self.board[self.rank] = x
        self.wall.wait()
        out = list(self.board)
        self.wall.wait()
        return out

    def Allreduce(self, x, out):
        out[...] = sum(self.allgather(x))

    def bcast(self, x, root=0):
        return self.allgather(x)[root]

    def gather(self, x, root=0):
        out = self.allgather(x)
        return out if self.rank == root else None

    def send(self, x, dest):
        self.boxes[self.rank, dest].put(x)

    def recv(self, source):
        return self.boxes[source, self.rank].get(timeout=60)

    def Isend(self, x, dest):
        self.send(x.copy(), dest)
        return self

    def Irecv(self, x, source):
        class Request:
            def Wait(_):
                x[...] = self.recv(source)

        return Request()

    def Wait(self):
        pass


def _on_threads(size, main):
    """``run_on_ranks(main)`` with threads as ranks; what the first returns."""
    boxes = {(a, b): queue.Queue() for a in range(size) for b in range(size)}
    wall, board, out = threading.Barrier(size, timeout=60), [None] * size, [None] * size

    def work(rank):
        out[rank] = run_on_ranks(main, _Rank(rank, size, boxes, wall, board))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert out[1:] == [None] * (size - 1)
    return out[0]


def test_the_exchanges_of_the_ranks(bar, monkeypatch):
    """The ranks do the iterations of one process on the same subdomains."""
    from morphogen import settings
    from morphogen.homogenization import fe

    lock, assemble = threading.Lock(), fe.assemble

    def one_at_a_time(*args, **kwargs):  # (threads of threads: not for the kernels)
        with lock:
            return assemble(*args, **kwargs)

    monkeypatch.setattr(fe, "assemble", one_at_a_time)
    monkeypatch.setattr(settings, "set_num_threads", lambda n: None)
    problem = StructuralProblem(bar, steel(), BAR)
    alone = problem.solve(solver=Domains(count=7), local=False)
    twice = _on_threads(3, lambda comm: [problem.solve(solver=Domains(count=7, comm=comm),
                                                       local=False) for _ in range(2)])  # fmt: skip
    scale = np.abs(alone.displacement).max()
    for result in twice:
        assert result.info["ranks"] == 3 and result.info["domains"] == 7
        assert result.info["iterations"] == alone.info["iterations"]
        assert result.info["directions"] == alone.info["directions"]
        assert np.abs(result.displacement - alone.displacement).max() < 1e-10 * scale


SCRIPT = """
import sys
import numpy as np
from morphogen import cli
from morphogen.structures import run_on_ranks
if sys.argv[1] == "fail":
    run_on_ranks(lambda comm: 1 / 0)
sys.exit(cli.main(sys.argv[1:]))
"""


def _configuration(folder):
    config = folder / "part.yaml"
    config.write_text(json.dumps({
        "structure": {
            "part": {"box": [20, 6, 6]},
            "unit": "millimeter",
            "mesh": {"size": 2.5},
            "material": {"young": 200e3, "poisson": 0.3},
            "conditions": BAR[:2],
            "local": False,
        },
        "outputs": {"directory": str(folder / "out"), "fields": []},
    }))  # fmt: skip
    return config


def test_configurations(tmp_path):
    pytest.importorskip("gmsh")
    config = _configuration(tmp_path)
    assert cli.main(["structure", str(config)]) == 0
    whole = json.loads((tmp_path / "out" / "structure.json").read_text())["results"]
    data = json.loads(config.read_text())
    data["structure"]["solver"] = {"method": "feti", "subdomains": 4, "directions": "all"}
    config.write_text(json.dumps(data))
    assert cli.main(["structure", str(config)]) == 0
    parts = json.loads((tmp_path / "out" / "structure.json").read_text())["results"]
    assert parts["compliance"] == pytest.approx(whole["compliance"], rel=1e-9)
    for bad in (
        {"method": "metis"},
        {"method": "amg", "subdomains": 3},
        {"method": "feti", "directions": "some"},
        {"method": "feti", "subdomains": 0},
    ):
        data["structure"]["solver"] = bad
        config.write_text(json.dumps(data))
        with pytest.raises(ConfigError, match=r"structure\.solver"):
            load_structure_config(config)


@pytest.mark.skipif(shutil.which("mpiexec") is None, reason="MPI")
def test_a_part_on_the_ranks_of_mpi(tmp_path):
    pytest.importorskip("mpi4py")
    pytest.importorskip("gmsh")
    config = _configuration(tmp_path)
    script = tmp_path / "ranks.py"
    script.write_text(SCRIPT)
    assert cli.main(["structure", str(config), "-o", str(tmp_path / "one")]) == 0
    run = ["mpiexec", "-n", "3", sys.executable, str(script)]
    done = subprocess.run([*run, "structure", str(config), "--mpi"], capture_output=True,
                          text=True, timeout=300)  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("results written") == 1
    one, three = (json.loads((tmp_path / d / "structure.json").read_text()) for d in ("one", "out"))
    assert three["results"]["compliance"] == pytest.approx(one["results"]["compliance"], rel=1e-8)
    # an error on the first rank ends them all
    done = subprocess.run([*run, "fail"], capture_output=True, text=True, timeout=120)
    assert done.returncode != 0 and "ZeroDivisionError" in done.stderr


@pytest.mark.parametrize("scheduler", sorted(parallel.SCHEDULERS))
def test_the_jobs_of_a_cluster(tmp_path, scheduler):
    config = _configuration(tmp_path)
    args = ["submit", str(config), "--scheduler", scheduler, "--tasks", "48", "--threads", "2",
            "--memory", "4G", "--setup", "module load mpi"]  # fmt: skip
    assert cli.main(args) == 0
    text = (tmp_path / "out" / f"{scheduler}_mpi.sh").read_text()
    ranks = {"slurm": "#SBATCH --ntasks=48 --cpus-per-task=2",
             "pbs": "#PBS -l select=48:ncpus=2:mpiprocs=1", "torque": "#PBS -l procs=96",
             "sge": "#$ -pe mpi 96", "oar": "#OAR -l /core=96,walltime=01:00:00",
             "lsf": "#BSUB -n 96"}[scheduler]  # fmt: skip
    lines = text.splitlines()
    assert ranks in lines and "module load mpi" in lines
    assert lines[-1].startswith("mpirun -n 48 ") and lines[-1].endswith("--mpi --threads 2")
    assert "%a" not in text and "%I" not in text and "[1-" not in text and "array" not in text
    assert cli.main([*args, "--launcher", "srun"]) == 0
    text = (tmp_path / "out" / f"{scheduler}_mpi.sh").read_text()
    assert text.splitlines()[-1].startswith("srun ")
    assert cli.main([*args, "--jobs", "2"]) == 2
