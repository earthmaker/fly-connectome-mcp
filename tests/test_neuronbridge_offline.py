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
    S._CACHE.clear()
    yield
    S._CACHE.clear()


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
