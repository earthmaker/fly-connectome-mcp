"""Offline tests for the neuPrint server: no network, no token."""

import pytest
import requests

from fly_connectome_mcp import neuprint as S

WRITE_FORMS = [
    "MATCH (n) DELETE n",
    "MATCH (n) DETACH DELETE n",
    "CREATE (n:Neuron {bodyId: 1})",
    "MATCH (n) SET n.type = 'x'",
    "MERGE (n:Neuron {bodyId: 1})",
    "MATCH (n) REMOVE n.type",
    "DROP INDEX foo",
    "FOREACH (x IN [1] | CREATE (:A))",
    "LOAD CSV FROM 'file:///x.csv' AS l RETURN l",
    "CALL dbms.procedures()",
    "MATCH (n:Neuron) CALL { WITH n DELETE n } RETURN 1",
    "match (n) delete n",
    # a write keyword in code position mid-statement: a start-of-statement anchor would miss it
    "MATCH (n:Neuron) WHERE n.bodyId=1447576662 SET n.type='hacked' RETURN n",
    # a literal elsewhere must not hide a SET in code position
    "MATCH (n:Neuron) WHERE n.type='x' SET n.instance='DELETE' RETURN n",
    # block comments do not nest in Neo4j; counting nesting would let this through
    "/* a /* b */ DELETE n */ MATCH (n) RETURN n",
]

READ_FORMS = [
    "MATCH (n:Neuron) WHERE n.type='DELETE' RETURN n",
    "MATCH (n:Neuron) WHERE n.type='EPG' RETURN n.bodyId AS b, 'SET/MERGE/DROP' AS note LIMIT 2",
    "MATCH (n:Neuron) RETURN n.bodyId LIMIT 1 // DELETE me",
    "MATCH (n:Neuron) /* SET MERGE DROP */ RETURN n.bodyId LIMIT 1",
    "MATCH (n:Neuron) WHERE n.instance =~ '(?i).*set.*' RETURN n LIMIT 1",
    "CALL db.labels() YIELD label RETURN label LIMIT 20",
    "MATCH (n:Neuron) WHERE n.`b'1(R)` = true RETURN n.bodyId LIMIT 1",
]


@pytest.mark.parametrize("q", WRITE_FORMS)
def test_write_cypher_rejected(q):
    assert S._is_write_cypher(q)
    assert S.custom_cypher(q).startswith("Rejected")


@pytest.mark.parametrize("q", READ_FORMS)
def test_read_cypher_allowed(q):
    assert not S._is_write_cypher(q)


def test_lit_escapes_quotes_and_backslashes():
    assert S._lit("a'b") == "'a\\'b'"
    assert S._lit("a\\b") == "'a\\\\b'"


def test_capn_boundary():
    rows = list(range(46))
    assert S._capn(rows, 46) == (rows, "46")
    shown, label = S._capn(rows, 45)
    assert len(shown) == 45 and "more exist" in label


def test_body_id_guides_on_type_name():
    with pytest.raises(ValueError, match='by="type"'):
        S._body_id("EPG", "neuron", by_hint=True)
    with pytest.raises(ValueError, match="find_neurons"):
        S.neuron_rois("EPG")


def test_find_neurons_rejects_unknown_field(monkeypatch):
    monkeypatch.setattr(S, "_cypher", lambda *a, **k: pytest.fail("must not query"))
    assert "not a searchable column" in S.find_neurons("EPG", field="name")


def test_roi_identifier_cannot_break_out(monkeypatch):
    seen = {}
    monkeypatch.setattr(S, "_cypher", lambda q, ds: seen.setdefault("q", q) and [])
    S.find_neurons("EPG", roi="XX` = true OR n.`EB")
    assert "(n.`XX`` = true OR n.``EB` = true)" in seen["q"]


def test_trim_value_states_full_length():
    long = "x" * 10640
    out = S._trim_value({"roiInfo": long})["roiInfo"]
    assert len(out) < 2100 and "10,640 chars in full" in out


def test_parse_roiinfo_failure_is_not_absence(monkeypatch):
    assert S._parse_roiinfo(None) == {}
    with pytest.raises(ValueError):
        S._parse_roiinfo("{broken")
    monkeypatch.setattr(S, "_cypher", lambda q, ds: [
        {"type": "X", "instance": "X_R", "roiInfo": "{broken", "pre": 1, "post": 2}])
    assert "does not mean the neuron has no ROIs" in S.neuron_rois("1")


def test_missing_token_raises_and_points_to_environment(monkeypatch):
    monkeypatch.setattr(S, "TOKEN", "")
    with pytest.raises(RuntimeError, match="No verdict") as e:
        S.list_datasets()
    assert "environment" in str(e.value)
    with pytest.raises(RuntimeError, match="NEUPRINT_TOKEN"):
        S._cypher("RETURN 1", None)


def _killer(tags):
    def fake(q, ds):
        if any(t in q for t in tags):
            raise RuntimeError("injected")
        if S._TAG_2HOP_IN in q:
            return [{"mid": 7, "mtype": "M", "w_in": 10}]
        if S._TAG_2HOP_OUT in q:
            return [{"mid": 7, "w_out": 5}]
        return [{"sa": 1, "sb": 2, "weight": 9}]
    return fake


def test_path_one_failed_query_keeps_the_others(monkeypatch):
    monkeypatch.setattr(S, "_cypher", _killer([S._TAG_1HOP]))
    out = S.connection_path("A", "B")
    assert "[1-hop direct] query failed" in out
    assert "via bodyId=7" in out


@pytest.mark.parametrize("tag", [S._TAG_2HOP_IN, S._TAG_2HOP_OUT])
def test_path_half_join_is_not_zero(monkeypatch, tag):
    monkeypatch.setattr(S, "_cypher", _killer([tag]))
    out = S.connection_path("A", "B")
    assert "[1-hop direct] 1" in out
    assert "[2-hop intermediates] query failed" in out
    assert "[2-hop intermediates] 0" not in out


def test_path_all_failed_raises(monkeypatch):
    monkeypatch.setattr(S, "_cypher", _killer([S._TAG_1HOP, S._TAG_2HOP_IN, S._TAG_2HOP_OUT]))
    with pytest.raises(RuntimeError, match="No verdict"):
        S.connection_path("A", "B")


def test_list_datasets_network_error_raises(monkeypatch):
    monkeypatch.setattr(S, "TOKEN", "t")

    def boom(*a, **k):
        raise requests.ConnectionError("injected")

    monkeypatch.setattr(S.requests, "get", boom)
    with pytest.raises(RuntimeError, match="No verdict"):
        S.list_datasets()
