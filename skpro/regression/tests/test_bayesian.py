"""Tests for BayesianLinearRegressor."""

import sys
import types

import pandas as pd


def _install_fake_pymc(monkeypatch, calls):
    pm = types.ModuleType("pymc")

    class _Model:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def _data(name, value, dims=None):
        return value

    def _deterministic(name, value, dims=None):
        return value

    def _set_data(mapping, coords=None):
        calls.append(("set_data", mapping, coords))

    def _sample_posterior_predictive(idata, **kwargs):
        calls.append(("sample_posterior_predictive", kwargs))
        return types.SimpleNamespace()

    pm.Model = _Model
    pm.Data = _data
    pm.Deterministic = _deterministic
    pm.Normal = lambda *a, **k: None
    pm.set_data = _set_data
    pm.sample_posterior_predictive = _sample_posterior_predictive
    pm.math = types.SimpleNamespace(dot=lambda a, b: 0)

    prior = types.ModuleType("pymc_marketing")
    prior_prior = types.ModuleType("pymc_marketing.prior")

    class _Prior:
        def __init__(self, *args, **kwargs):
            pass

        def create_variable(self, name):
            return name

    prior_prior.Prior = _Prior
    monkeypatch.setitem(sys.modules, "pymc", pm)
    monkeypatch.setitem(sys.modules, "pymc_marketing", prior)
    monkeypatch.setitem(sys.modules, "pymc_marketing.prior", prior_prior)
    monkeypatch.setitem(sys.modules, "arviz", types.ModuleType("arviz"))
    return pm


def test_predictive_sampling_uses_random_seed(monkeypatch):
    """Posterior predictive sampling should use the configured random seed."""
    calls = []
    _install_fake_pymc(monkeypatch, calls)

    from skpro.regression.bayesian import BayesianLinearRegressor

    X = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    y = pd.DataFrame({"y": [1.0, 2.0]})

    reg = BayesianLinearRegressor(
        sampler_config={
            "draws": 10,
            "tune": 10,
            "chains": 1,
            "target_accept": 0.9,
            "random_seed": 7,
            "progressbar": False,
        }
    )

    # simulate fitted state
    reg._is_fitted = True
    reg._X = X
    reg._y = y
    reg._sampler_config = {**reg.default_sampler_config, **reg.sampler_config}
    class _Ctx:
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc, tb):
            return False
    reg.model = _Ctx()

    class _Idata:
        def groups(self):
            return []

        def extend(self, value):
            calls.append(("extend", value))

    reg.idata = _Idata()

    def _sample_dataset(group_name, return_type=None):
        return group_name

    monkeypatch.setattr(reg, "_sample_dataset", _sample_dataset)

    reg.sample_in_sample_posterior_predictive()
    reg._predict_proba(X)

    predictive_calls = [
        kwargs for name, kwargs in calls if name == "sample_posterior_predictive"
    ]
    assert len(predictive_calls) == 2
    assert predictive_calls[0]["random_seed"] == 7
    assert predictive_calls[1]["random_seed"] == 7
