"""Live regression tests against frozen releases (run with: pytest -m live).

Values were measured on frozen data (hemibrain:v1.2.1 last-mod 2020-12-05, MANC v1.2.3,
NeuronBridge v3_10_0). If a NeuronBridge data version change moves scores, update them.
"""

import os
import re

import pytest

from fly_connectome_mcp import neuprint as NP
from fly_connectome_mcp import neuronbridge as NB

pytestmark = pytest.mark.live
needs_token = pytest.mark.skipif(not os.environ.get("NEUPRINT_TOKEN"), reason="NEUPRINT_TOKEN not set")


@needs_token
def test_two_hop_weights_are_not_multiplied():
    out = NP.connection_path("EPG", "PEN_a(PEN1)", limit=20)
    assert "w=   51  416642425 -> 508793049" in out
    assert "via bodyId=858587718 type=ExR6  (in w=4261, out w=1933)" in out


@needs_token
def test_two_hop_matches_partner_tool():
    path = NP.connection_path("EPG", "PEN_a(PEN1)", limit=50)
    down = NP.neuron_connections("EPG", by="type", limit=2000)
    up = NP.neuron_connections("PEN_a(PEN1)", by="type", direction="upstream", limit=2000)
    w_down = {int(m.group(2)): int(m.group(1)) for m in re.finditer(r"w=\s*(\d+)\s+bodyId=(\d+)", down)}
    w_up = {int(m.group(2)): int(m.group(1)) for m in re.finditer(r"w=\s*(\d+)\s+bodyId=(\d+)", up)}
    rows = re.findall(r"via bodyId=(\d+) .*?\(in w=(\d+), out w=(\d+)\)", path)
    assert rows
    for mid, win, wout in rows:
        assert w_down[int(mid)] == int(win) and w_up[int(mid)] == int(wout)


@needs_token
def test_roi_rows_are_nested_and_totals_come_from_neuron():
    out = NP.neuron_rois("1447576662")
    assert "pre=676  post=5107" in out
    assert "3.0x" in out


@needs_token
def test_roi_name_with_apostrophe():
    out = NP.find_neurons(".*", roi="b'1(R)", limit=3)
    assert "bodyId=" in out


@needs_token
def test_dataset_argument_is_honoured():
    out = NP.find_neurons("^MNad.*", roi="LegNp(T1)(R)", limit=3, dataset="manc:v1.2.3")
    assert "bodyId=10473  type=MNad21" in out
    assert "No matching neurons" in NP.find_neurons("^MNad.*", roi="LegNp(T1)(R)", limit=3)


def test_same_body_id_differs_across_datasets():
    out = NB.resolve_body("12191")
    assert "GFC1" in out and "AVLP577" in out
    assert "several datasets" in out


def test_em_to_lm_line_ranking():
    out = NB.em_to_lm("11581", "manc", top=3)
    assert "type=IN17A020" in out
    assert "1 | SS46709 | 50000" in out


def test_pppm_absent_for_manc():
    assert "no PPPM result file" in NB.em_to_lm("11581", "manc", method="pppm")


def test_batch_lists_failures_above_table():
    out = NB.batch_em_to_lm("11581, 13607, 99999999999", "manc", top=2, library="split")
    head, _, table = out.partition("bodyId\ttype")
    assert "2 ok, 1 failed" in head and "FAILED 99999999999" in head


def test_split_availability_curated():
    pytest.importorskip("psycopg2")
    out = NB.split_availability("SS47261")
    assert "AD VT008153 / DBD VT029570" in out
    assert "#87456" in out
