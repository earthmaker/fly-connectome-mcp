"""Offline tests for the NeuronBridge server: no network."""

import pytest
import requests

from fly_connectome_mcp import neuronbridge as S


def _row(name, score, lib="L"):
    return {"image": {"publishedName": name, "libraryName": lib}, "normalizedScore": score}


def test_dedupe_keeps_best_sample_per_line():
    rows = [_row("R1", 10), _row("R1", 30), _row("R2", 20)]
    out = S._dedupe_by_line(rows, "normalizedScore", reverse=True)
    assert [(x["image"]["publishedName"], x["normalizedScore"]) for x in out] == [("R1", 30), ("R2", 20)]


def test_dataset_alias():
    assert S._match_dataset("FlyEM_MANC_v1.2.1", "manc")
    assert not S._match_dataset("FlyEM_Hemibrain_v1.2.1", "manc")
    assert S._match_dataset("anything", "")


def test_availability_hint():
    assert "not a stock" in S._avail("FlyLight Split-GAL4 Omnibus Broad", "IS12345")
    assert "BDSC" in S._avail("FlyLight Split-GAL4 Drivers", "SS1")
    assert "check stock" in S._avail("FlyLight Split-GAL4 Omnibus Broad", "SS2")


def test_non_integer_body_id():
    assert "must be an integer" in S.resolve_body("abc")


@pytest.fixture
def broken_network(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("injected")

    monkeypatch.setattr(S._S, "get", boom)
    monkeypatch.setattr(S._S, "post", boom)
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    S._clear_cache()
    yield
    S._clear_cache()


@pytest.mark.parametrize("call", [
    lambda: S.em_to_lm("11581", "manc", top=3),
    lambda: S.split_line_info("SS46709"),
    lambda: S.nb_status(),
    lambda: S.batch_em_to_lm("11581, 13607", "manc", top=2),
])
def test_network_failure_raises_not_returns(broken_network, call):
    with pytest.raises(RuntimeError, match="No verdict"):
        call()


def test_chado_failure_is_one_section(monkeypatch):
    monkeypatch.setattr(S, "_resolve_hemidrivers",
                        lambda line: ({"ad": "VT1", "dbd": "VT2", "genotype": "", "source": "x"}, ""))

    def boom(*a, **k):
        raise OSError("injected")

    monkeypatch.setattr(S, "_chado_stocks", boom)
    out = S.split_availability("SS1")
    assert out.startswith("SS1 - AD VT1 / DBD VT2")
    assert "Chado lookup failed OSError: injected" in out


@pytest.mark.parametrize("call, msg", [
    (lambda: S.em_to_lm("11581", "manc", gender="male-ish"), "gender="),
    (lambda: S.em_to_lm("11581", "manc", library="splt"), "library="),
    (lambda: S.em_to_lm("11581", "manc", top=-1), "top="),
    (lambda: S.batch_em_to_lm("11581", "manc", top=0), "top="),
    (lambda: S.split_line_info("SS46709", area="Ventral"), "area="),
    (lambda: S.split_line_info("../../config"), "not a driver line name"),
    (lambda: S.lm_to_em("R68B06", max_images=0), "max_images="),
    (lambda: S.lm_to_em("R68B06", dataset="nonsense"), "not a known alias"),
    (lambda: S.rank_of_lines("11581", "manc", "R1", method="foo"), "cds or pppm"),
])
def test_invalid_filters_are_named_not_empty(monkeypatch, call, msg):
    monkeypatch.setattr(S, "_meta", lambda *a, **k: pytest.fail("must not query"))
    assert msg in call()


def test_gender_aliases_normalise():
    assert S._check(gender="Male")[0] == "m"
    assert S._check(gender="F")[0] == "f"


def test_fullwidth_digits_rejected():
    assert "must be an integer" in S.resolve_body("１１５８１")


def test_meta_cache_is_bounded(monkeypatch):
    class R:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {}
    monkeypatch.setattr(S, "_version", lambda: "v")
    monkeypatch.setattr(S, "_get_retry", lambda *a, **k: R())
    S._clear_cache()
    for i in range(S._META_CACHE_MAX + 10):
        S._meta(f"x/{i}.json")
    assert len(S._META_CACHE) == S._META_CACHE_MAX
    S._clear_cache()


def test_filter_samples_before_ranking_lines():
    rows = [
        {"image": {"publishedName": "SS1", "gender": "f", "libraryName": "L"}, "normalizedScore": 45000},
        {"image": {"publishedName": "SS1", "gender": "m", "libraryName": "L"}, "normalizedScore": 42000},
    ]
    out = S._dedupe_by_line(S._filter_samples(rows, "m", "all"), "normalizedScore", True)
    assert [(x["image"]["publishedName"], x["normalizedScore"]) for x in out] == [("SS1", 42000)]


def test_chado_exclusion_is_in_sql(monkeypatch):
    calls = []
    monkeypatch.setattr(S, "_resolve_hemidrivers",
                        lambda line: ({"ad": "VT1", "dbd": "VT2", "genotype": "", "source": "x"}, ""))
    monkeypatch.setattr(S, "_chado_stocks", lambda *n, exclude="", limit=20: calls.append((n, exclude)) or [])
    S.split_availability("SS1")
    assert (("VT1-p65.AD",), "GAL4.DBD") in calls and (("VT2-GAL4.DBD",), "p65.AD") in calls
