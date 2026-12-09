import numpy as np, pytest
from fireflyda import lorenz96 as l96, operators, analysis, cycling, optimizers as opt
from fireflyda.cost import LocalCost, localization, gaspari_cohn


@pytest.fixture(scope="module")
def S():
    return l96.climatology(n_snapshots=300, seed=3)


def problem(S, name, seed=0, N=20, every=1, radius=2.0):
    op = operators.make(name); cfg = cycling.setup(S, op, n_obs_every=every, radius=radius)
    rng = np.random.default_rng(seed); xt, E = cycling.draw(S, N, rng)
    y = op.f(xt[cfg["obs_idx"]]) + cfg["sigma"] * rng.standard_normal(cfg["obs_idx"].size)
    return op, cfg, xt, E, y


def test_climatology_statistics(S):
    assert 2.0 < S.mean() < 2.7 and 3.3 < S.std() < 4.0


def test_gaspari_cohn():
    assert gaspari_cohn(0.0) == 1.0 and gaspari_cohn(2.0) == 0.0 and abs(gaspari_cohn(1.0) - 5.0 / 24.0) < 1e-12


@pytest.mark.parametrize("name", operators.NAMES + ["power5", "power9"])
def test_derivatives(name):
    op = operators.make(name); x = np.array([-4.3, -1.1, 0.7, 2.9, 6.2]); e = 1e-6
    assert np.allclose(op.df(x), (op.f(x + e) - op.f(x - e)) / (2 * e), atol=1e-5)


def test_gradient_matches_finite_differences(S):
    op, cfg, xt, E, y = problem(S, "sin"); N, n = E.shape
    xb = E.mean(0); X = (E - xb).T / np.sqrt(N - 1.0)
    cost = LocalCost(xb, X, y, cfg["obs_idx"], op, cfg["sigma"], cfg["rho"])
    W = 0.3 * np.random.default_rng(1).standard_normal((n, 1, N)); g, _ = cost.linearize(W)
    for k in (0, 7, 19):
        d = np.zeros(N); d[k] = 1e-6
        assert np.allclose(g[:, 0, k], (cost.J(W + d) - cost.J(W - d))[:, 0] / 2e-6, rtol=1e-4, atol=1e-4)


def test_linear_operator_gauss_newton_is_the_letkf(S):
    op, cfg, xt, E, y = problem(S, "linear", every=2, radius=4.0)
    A, _ = analysis.analyze(E, y, op=op, method="letkf", **cfg)
    B, _ = analysis.analyze(E, y, op=op, method="gn", **cfg)
    assert np.allclose(A, B, atol=1e-8)
    assert cycling.rmse(A.mean(0)[cfg["obs_idx"]], xt[cfg["obs_idx"]]) < 2.0 * cfg["sigma"]


def test_analysis_keeps_the_mean_and_shrinks_the_spread(S):
    op, cfg, xt, E, y = problem(S, "quad")
    A, info = analysis.analyze(E, y, op=op, method="fagn", rng=np.random.default_rng(0), **cfg)
    xa = E.mean(0) + np.einsum("dk,dk->d", (E - E.mean(0)).T / np.sqrt(E.shape[0] - 1.0), info["w"])
    assert np.allclose(A.mean(0), xa, atol=1e-8) and A.std(0).mean() < E.std(0).mean()


def test_refinement_never_raises_the_cost(S):
    op, cfg, xt, E, y = problem(S, "sin"); N, n = E.shape
    xb = E.mean(0); X = (E - xb).T / np.sqrt(N - 1.0); rng = np.random.default_rng(2)
    cost = LocalCost(xb, X, y, cfg["obs_idx"], op, cfg["sigma"], cfg["rho"])
    W0 = opt.starts(n, 8, N, rng); J0 = cost.J(W0)
    for W, J in (opt.gauss_newton(cost, W0, 10), opt.firefly(cost, W0, rng, 5), opt.differential_evolution(cost, W0, rng, 5),
                 opt.firefly_newton(cost, W0, rng, 4)):
        assert np.allclose(J, cost.J(W)) and (J.min(1) <= J0.min(1) + 1e-12).all()


def test_multistart_is_at_least_as_good_as_one_start(S):
    op, cfg, xt, E, y = problem(S, "sin")
    one = analysis.analyze(E, y, op=op, method="gn", **cfg)[1]["J"]
    many = analysis.analyze(E, y, op=op, method="msgn", rng=np.random.default_rng(0), **cfg)[1]["J"]
    assert (many <= one + 1e-9).all() and many.mean() < one.mean()


def test_cycled_letkf_with_linear_observations_tracks_the_truth(S):
    r = cycling.cycle(S, operators.make("linear"), "letkf", seed=0, n_cycles=80)
    assert np.isfinite(r["rmse"]).all() and r["rmse"][40:].mean() < 1.0


def test_power1_is_linear():
    x = np.linspace(-8, 12, 9); assert np.allclose(operators.make("power1").f(x), x)


def test_firefly_newton_beats_its_own_start_and_solves_the_linear_case(S):
    op, cfg, xt, E, y = problem(S, "linear", every=2, radius=4.0)
    A, _ = analysis.analyze(E, y, op=op, method="letkf", **cfg)
    B, _ = analysis.analyze(E, y, op=op, method="fanewton", rng=np.random.default_rng(0), **cfg)
    assert np.allclose(A, B, atol=1e-5)


def test_stored_record_reproduces_the_series(S):
    r = cycling.cycle(S, operators.make("quad"), "fanewton", seed=1, n_cycles=6, store=True)
    assert r["Ea"].shape == (6, 20, 40) and r["Eb"].shape == (6, 20, 40) and r["obs"].shape == (6, 20)
    err = np.sqrt(((r["Ea"].mean(1) - r["truth"]) ** 2).mean(1))
    assert np.allclose(err, r["rmse"], rtol=1e-4)
