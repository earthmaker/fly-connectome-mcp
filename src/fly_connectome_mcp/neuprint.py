"""
neuPrint MCP server: live, read-only queries against Drosophila EM connectomes
hosted on neuPrint (https://neuprint.janelia.org): hemibrain, MANC, male CNS,
optic lobe, BANC and others.

Design: a few high-level tools shaped around circuit-tracing questions, plus one
read-only `custom_cypher` escape hatch for anything they cannot express.

Environment:
  NEUPRINT_TOKEN    required. neuprint.janelia.org -> Account -> Auth Token
  NEUPRINT_SERVER   default https://neuprint.janelia.org
  NEUPRINT_DATASET  default hemibrain:v1.2.1 (every tool also takes `dataset=`)
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests
from mcp.server.fastmcp import FastMCP

SERVER = os.environ.get("NEUPRINT_SERVER", "https://neuprint.janelia.org").rstrip("/")
TOKEN = os.environ.get("NEUPRINT_TOKEN", "")
DEFAULT_DATASET = os.environ.get("NEUPRINT_DATASET", "hemibrain:v1.2.1")

_TOKEN_HELP = (
    "NEUPRINT_TOKEN is not set. Log in at neuprint.janelia.org, copy the Auth Token from the "
    "Account menu, and pass it through the environment of the MCP server (for example an "
    "`env` block that references a variable). Do not paste the token into a config file "
    "that is committed to git."
)

mcp = FastMCP("neuprint")

# --- read-only gate for custom Cypher -----------------------------------------
_WRITE_KEYWORDS = re.compile(
    r"\b(CREATE|DELETE|DETACH|SET|MERGE|REMOVE|DROP|FOREACH|LOAD\s+CSV|"
    r"GRANT|DENY|REVOKE|TERMINATE|ALTER|START\s+DATABASE|STOP\s+DATABASE)\b",
    re.IGNORECASE,
)
# CALL is allowed only for subqueries (CALL { ... }) and a short list of read-only
# procedures. Anything else (dbms.*, apoc.cypher.doIt, apoc.refactor.*, ...) is rejected.
_CALL = re.compile(r"\bCALL\b\s*([^\s({]*(?:\s*\.\s*[^\s({]+)*)", re.IGNORECASE)
_READ_PROCEDURES = {
    "db.labels", "db.relationshiptypes", "db.propertykeys", "db.schema.visualization",
    "db.schema.nodetypeproperties", "db.schema.reltypeproperties", "db.indexes",
}


def _cypher_scan_mask(cypher: str) -> str:
    """Return a copy used only for keyword scanning: string literals and comments are
    replaced by one space, so a write keyword inside a value or comment does not
    reject a legitimate read (e.g. `WHERE n.type='DELETE'`, `// DELETE me`).

    Do not "fix" false positives with a statement-start anchor (`^\\s*(CREATE|...)`):
    a mid-statement `SET` or a subquery `CALL { ... DELETE ... }` would then pass.

    - '...' and "..." literals are removed. Cypher escapes with a backslash.
    - // and /* */ comments are removed. Block comments do not nest (Neo4j grammar);
      counting nesting would let `/* a /* b */ DELETE */` through.
    - `backtick` identifiers are kept verbatim. ROI names are property names and may
      contain an apostrophe (`b'1(R)`), which must not open a fake literal.

    Known gap: an unterminated literal swallows the rest of the query and passes.
    neuPrint rejects such queries with HTTP 400, so this gate guards against mistakes,
    not against an adversary. The real barrier is the read-only server.
    """
    out: list[str] = []
    i, n = 0, len(cypher)
    while i < n:
        c = cypher[i]
        if c == "'" or c == '"':
            j = i + 1
            while j < n:
                if cypher[j] == "\\":
                    j += 2
                    continue
                if cypher[j] == c:
                    j += 1
                    break
                j += 1
            out.append(" ")
            i = j
        elif c == "`":
            j = i + 1
            while j < n:
                if cypher[j] == "`":
                    if j + 1 < n and cypher[j + 1] == "`":  # `` is an escaped backtick
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            out.append(cypher[i:j])
            i = j
        elif c == "/" and cypher.startswith("//", i):
            j = cypher.find("\n", i)
            i = n if j < 0 else j
            out.append(" ")
        elif c == "/" and cypher.startswith("/*", i):
            j = cypher.find("*/", i + 2)
            i = n if j < 0 else j + 2
            out.append(" ")
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _is_write_cypher(cypher: str) -> bool:
    """True if the query must be rejected. Execution always uses the original string.

    Rejected outright: unicode escapes (Cypher decodes \\uXXXX before lexing, so they could
    smuggle a quote or a keyword past the scan) and bare carriage returns (Neo4j ends a
    // comment at CR, the scanner at LF)."""
    if "\\u" in cypher or "\\U" in cypher or "\r" in cypher:
        return True
    masked = _cypher_scan_mask(cypher)
    if _WRITE_KEYWORDS.search(masked):
        return True
    for m in _CALL.finditer(masked):
        name = re.sub(r"[\s`]", "", m.group(1)).lower()
        if name and name not in _READ_PROCEDURES:
            return True
    return False


def _lit(s: Any) -> str:
    """Escape a value as a single-quoted Cypher string literal."""
    return "'" + str(s).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _body_id(value: Any, arg: str, by_hint: bool = False) -> int:
    """Parse a bodyId. The most common mistake is passing a cell type name; say what to do."""
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(
            f"{arg}={value!r} is not a bodyId (integer). "
            + ('If you meant a cell type name, also pass by="type". ' if by_hint else "")
            + "If you do not know the bodyId, look it up with find_neurons(pattern=...) first."
        ) from None


def _bad_choice(name: str, value: Any, allowed: tuple) -> str | None:
    if value not in allowed:
        return f"{name}={value!r} is not valid: use one of {', '.join(repr(a) for a in allowed)}."
    return None


def _bad_limit(limit: int) -> str | None:
    return None if int(limit) >= 1 else f"limit={limit} is not valid: use 1 or more."


# Stable tags on the three connection_path queries, so fault-injection tests can pick
# which query to break without depending on variable names inside the Cypher.
_TAG_1HOP = "// neuprint-mcp:path-1hop"
_TAG_2HOP_IN = "// neuprint-mcp:path-2hop-in"
_TAG_2HOP_OUT = "// neuprint-mcp:path-2hop-out"


def _cypher(cypher: str, dataset: str | None) -> list[dict[str, Any]]:
    """Run Cypher through neuPrint /api/custom/custom and return a list of dicts."""
    if not TOKEN:
        raise RuntimeError(_TOKEN_HELP)
    ds = dataset or DEFAULT_DATASET
    resp = requests.post(
        f"{SERVER}/api/custom/custom",
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        json={"cypher": cypher, "dataset": ds},
        timeout=120,
    )
    if resp.status_code == 401:
        raise RuntimeError("Authentication failed (401): NEUPRINT_TOKEN is expired or wrong.")
    resp.raise_for_status()
    body = resp.json()
    cols = body.get("columns", [])
    return [dict(zip(cols, row)) for row in body.get("data", [])]


def _try_cypher(cypher: str, dataset: str | None) -> tuple[list[dict[str, Any]], str | None]:
    """Like _cypher but never raises: returns ([], reason) on failure, so that one failed
    query among several parallel ones does not discard the others. Callers must print
    "query failed" and "0 rows" differently."""
    try:
        return _cypher(cypher, dataset), None
    except Exception as e:  # the reason is shown to the user, not swallowed
        return [], f"{type(e).__name__}: {e}"


def _parse_roiinfo(raw: Any) -> dict[str, dict[str, int]]:
    """Empty roiInfo (None or "") means the neuron has no ROI data: return {}.
    A value that cannot be parsed raises ValueError, because returning {} would make a
    parse failure look like "this neuron has no ROI distribution"."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        d = json.loads(raw)
    except (ValueError, TypeError) as e:
        raise ValueError(f"could not parse roiInfo ({type(e).__name__}): {str(raw)[:80]!r}") from e
    if not isinstance(d, dict):
        raise ValueError(f"roiInfo is not an object ({type(d).__name__}): {str(raw)[:80]!r}")
    return d


# A row limit does not limit the size of one value: a single roiInfo JSON string can be
# tens of thousands of characters. Long values are cut, and the full length is stated,
# so a cut value never passes for a complete one.
_FIELD_SHOW = 2000


def _trim_value(v, _depth=0):
    if isinstance(v, str) and len(v) > _FIELD_SHOW:
        return v[:_FIELD_SHOW] + f"...<<truncated: {len(v):,} chars in full>>"
    if _depth < 3:
        if isinstance(v, dict):
            return {k: _trim_value(x, _depth + 1) for k, x in v.items()}
        if isinstance(v, list):
            return [_trim_value(x, _depth + 1) for x in v]
    return v


def _trim_row(r):
    return _trim_value(r) if isinstance(r, (dict, list)) else r


def _capn(rows: list, limit: int) -> tuple[list, str]:
    """Truncation notice. Queries ask for limit+1 rows, so whether more exist is known
    without an extra round trip."""
    if len(rows) <= limit:
        return rows, f"{len(rows)}"
    return rows[:limit], f"{limit} shown (more exist: raise limit)"


def _abstain(what: str, reason: str) -> RuntimeError:
    """A query that could not run is an error, not an empty answer."""
    return RuntimeError(f"No verdict: could not {what} (this is not an absence): {reason}")


# ============================================================================
# 1) Datasets
# ============================================================================
@mcp.tool()
def list_datasets(dataset: str = "", show_rois: bool = False) -> str:
    """List the connectome datasets on this neuPrint server with descriptions and ROI names.
    Call this first to choose a volume (hemibrain = central brain, manc = male VNC, ...).
    - dataset: if given, return that dataset's description and its top-level ROI names.
      ROI names are the exact vocabulary find_neurons(roi=...) needs (`LegNp(T1)(R)`,
      `b'1(R)`); a mistyped ROI name silently returns 0 neurons.
    - show_rois: list every ROI instead of only top-level ones (can be thousands)."""
    if not TOKEN:
        raise _abstain("list neuPrint datasets", _TOKEN_HELP)
    try:
        r = requests.get(
            f"{SERVER}/api/dbmeta/datasets",
            headers={"Authorization": f"Bearer {TOKEN}"},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
    except requests.RequestException as e:
        raise _abstain("list neuPrint datasets", f"{type(e).__name__}: {e}") from e

    if dataset:
        meta = data.get(dataset)
        if meta is None:
            near = [k for k in data if dataset.split(":")[0] in k]
            return (f"'{dataset}' is not a dataset on this server.\n"
                    + (f"  Similar names: {', '.join(near)}\n" if near else "")
                    + f"  All: {', '.join(sorted(data))}")
        rois = meta.get("ROIs") if show_rois else meta.get("superLevelROIs")
        label = "All ROIs" if show_rois else "Top-level ROIs"
        desc = " ".join((meta.get("description") or "").split())
        lines = [
            f"* {dataset}",
            f"  uuid={meta.get('uuid', '')}  last-mod={meta.get('last-mod', 'unknown')}",
            f"  info: {meta.get('info', '')}",
            f"  description: {desc}",
            f"  {label}: {len(rois or [])}",
        ]
        for name in sorted(rois or []):
            lines.append(f"    {name}")
        if not show_rois:
            lines.append(f"  (all {len(meta.get('ROIs') or [])} ROIs: show_rois=True)")
        return "\n".join(lines)

    lines = [f"Server: {SERVER}", f"Default dataset (NEUPRINT_DATASET): {DEFAULT_DATASET}",
             f"{len(data)} datasets:", ""]
    for name in sorted(data):
        meta = data[name]
        desc = " ".join((meta.get("description") or "").split())
        lines.append(
            f"- {name}  last-mod={meta.get('last-mod', 'unknown')}"
            f"  ROIs={len(meta.get('ROIs') or [])} (top-level {len(meta.get('superLevelROIs') or [])})"
        )
        if desc:
            lines.append(f"    {desc[:160]}{'...' if len(desc) > 160 else ''}")
    lines.append("")
    lines.append('ROI names: list_datasets(dataset="<name>"). They are the vocabulary of find_neurons(roi=...).')
    return "\n".join(lines)


# ============================================================================
# 2) Find neurons
# ============================================================================
@mcp.tool()
def find_neurons(
    pattern: str,
    field: str = "type",
    roi: str = "",
    status: str = "",
    limit: int = 50,
    dataset: str = "",
) -> str:
    """Find neurons whose type or instance matches a regular expression (case-insensitive).
    Example: pattern="PAM.*" for PAM dopaminergic neurons, pattern="^EPG$".
    - field: 'type' (cell type) or 'instance'
    - roi: only neurons with synapses in this ROI (e.g. "EB", "FB", "CX")
    - status: reconstruction status filter, e.g. 'Traced'
    - limit: maximum rows (default 50, largest pre+post first)
    Returns bodyId, type, instance, status, pre (output synapses), post (input synapses)."""
    if _bad_limit(limit):
        return _bad_limit(limit)
    if field not in ("type", "instance"):
        # Falling back to 'type' would silently answer a different question.
        return f"field={field!r} is not a searchable column: use 'type' or 'instance'."
    col = "n.instance" if field == "instance" else "n.type"
    where = [f"{col} =~ {_lit('(?i)' + pattern)}"]
    if status:
        where.append(f"n.status = {_lit(status)}")
    if roi and "\\" in roi:
        return f"roi={roi!r} is not a valid ROI name (backslashes are not allowed)."
    if roi:
        # An ROI is a property name, not a value. Double any backtick so the identifier
        # cannot be closed early, and parenthesise so an injected OR cannot escape the AND.
        where.append("(n.`" + str(roi).replace("`", "``") + "` = true)")
    q = (
        "MATCH (n:Neuron) WHERE " + " AND ".join(where) + " "
        "RETURN n.bodyId AS bodyId, n.type AS type, n.instance AS instance, "
        "n.status AS status, n.pre AS pre, n.post AS post "
        f"ORDER BY coalesce(n.pre,0)+coalesce(n.post,0) DESC LIMIT {int(limit) + 1}"
    )
    rows = _cypher(q, dataset or None)
    if not rows:
        return (f"No matching neurons (pattern={pattern!r}, field={field}, "
                f"dataset={dataset or DEFAULT_DATASET}). This holds for this dataset and field only; "
                f"another dataset may have them.")
    rows, qty = _capn(rows, limit)
    out = [f"Neurons: {qty}  dataset={dataset or DEFAULT_DATASET}"]
    for r in rows:
        out.append(
            f"  bodyId={r['bodyId']}  type={r.get('type')}  "
            f"instance={r.get('instance')}  status={r.get('status')}  "
            f"pre={r.get('pre')} post={r.get('post')}"
        )
    return "\n".join(out)


# ============================================================================
# 3) Synaptic partners
# ============================================================================
@mcp.tool()
def neuron_connections(
    neuron: str,
    direction: str = "downstream",
    min_weight: int = 3,
    by: str = "bodyId",
    limit: int = 50,
    dataset: str = "",
) -> str:
    """Synaptic partners of one neuron, or of a whole cell type, ranked by synapse count.
    - neuron: a bodyId (e.g. "1234567"), or a cell type name when by="type"
    - by: 'bodyId' or 'type'
    - direction: 'downstream' (targets this neuron sends to) or 'upstream' (its inputs)
    - min_weight: minimum synapses per connection (default 3, drops weak noise)
    - limit: maximum partners
    Returns partner bodyId, type, instance and weight (synapse count)."""
    bad = (_bad_choice("direction", direction, ("downstream", "upstream"))
           or _bad_choice("by", by, ("bodyId", "type")) or _bad_limit(limit))
    if bad:
        return bad
    if by == "type":
        src = f"a.type = {_lit(neuron)}"
    else:
        src = f"a.bodyId = {_body_id(neuron, 'neuron', by_hint=True)}"
    if direction == "upstream":
        pat = "(b:Neuron)-[w:ConnectsTo]->(a:Neuron)"
    else:
        pat = "(a:Neuron)-[w:ConnectsTo]->(b:Neuron)"
    q = (
        f"MATCH {pat} WHERE {src} AND w.weight >= {int(min_weight)} "
        "RETURN b.bodyId AS bodyId, b.type AS type, b.instance AS instance, "
        "sum(w.weight) AS weight "
        f"ORDER BY weight DESC LIMIT {int(limit) + 1}"
    )
    rows = _cypher(q, dataset or None)
    if not rows:
        return f"No {direction} partners (neuron={neuron}, min_weight={min_weight})."
    arrow = "<- inputs" if direction == "upstream" else "-> targets"
    rows, qty = _capn(rows, limit)
    out = [f"{direction} partners of {neuron}: {qty}  {arrow}  dataset={dataset or DEFAULT_DATASET}"]
    for r in rows:
        out.append(
            f"  w={r['weight']:>5}  bodyId={r['bodyId']}  "
            f"type={r.get('type')}  instance={r.get('instance')}"
        )
    return "\n".join(out)


# ============================================================================
# 4) Paths of one or two hops
# ============================================================================
@mcp.tool()
def connection_path(
    source: str,
    target: str,
    by: str = "type",
    min_weight: int = 3,
    max_hops: int = 2,
    limit: int = 50,
    dataset: str = "",
) -> str:
    """Direct (1-hop) connections from source to target, and paths through one
    intermediate neuron (2-hop). Use it to find the interneurons that bridge two populations.
    - source/target: cell type names (by='type') or bodyIds (by='bodyId')
    - max_hops: 1 (direct only) or 2 (direct + one intermediate, default)
    - min_weight: minimum synapses per connection
    For 2-hop rows:
      `in w`  = synapses from the source population onto the intermediate
      `out w` = synapses from the intermediate onto the target population
      Both count only connections >= min_weight. Rows are ranked by in w + out w,
      ties by bodyId.
    The three queries run in parallel. If one fails, the others are still reported and the
    failed section says "query failed" with the reason. Do not read that as 0 connections."""
    bad = (_bad_choice("by", by, ("type", "bodyId")) or _bad_choice("max_hops", int(max_hops), (1, 2))
           or _bad_limit(limit))
    if bad:
        return bad
    if by == "bodyId":
        s = f"a.bodyId = {_body_id(source, 'source', by_hint=True)}"
        t = f"b.bodyId = {_body_id(target, 'target', by_hint=True)}"
    else:
        s, t = f"a.type = {_lit(source)}", f"b.type = {_lit(target)}"
    mw = int(min_weight)
    ds = dataset or None
    two_hop = int(max_hops) >= 2
    out: list[str] = [f"Path: {source} -> {target} (dataset={dataset or DEFAULT_DATASET})"]

    q_direct = (
        f"{_TAG_1HOP}\n"
        f"MATCH (a:Neuron)-[w:ConnectsTo]->(b:Neuron) WHERE {s} AND {t} "
        f"AND w.weight >= {mw} "
        "RETURN a.bodyId AS sa, b.bodyId AS sb, sum(w.weight) AS weight "
        f"ORDER BY weight DESC LIMIT {int(limit) + 1}"
    )

    # Why two separate queries instead of one (a)-[w1]->(m)-[w2]->(b) pattern grouped by m:
    # that pattern sums w1 once per matched b and w2 once per matched a, multiplying the
    # weights by a factor that differs per intermediate and reorders the ranking.
    # Measured on hemibrain:v1.2.1 EPG -> PEN_a(PEN1), intermediate 858587718: true 4261/1933,
    # single-pattern 85220/88918. A server-side two-stage aggregation gets the numbers right
    # but the planner blows up 10-40x on some type pairs. Two one-stage aggregations joined
    # in Python stay flat (1.0-1.9 s) and, run in parallel, cost one round trip of wall time.
    q_in = (
        f"{_TAG_2HOP_IN}\n"
        f"MATCH (a:Neuron)-[w1:ConnectsTo]->(m:Neuron) WHERE {s} AND w1.weight >= {mw} "
        "RETURN m.bodyId AS mid, m.type AS mtype, sum(w1.weight) AS w_in"
    ) if two_hop else None
    q_out = (
        f"{_TAG_2HOP_OUT}\n"
        f"MATCH (m:Neuron)-[w2:ConnectsTo]->(b:Neuron) WHERE {t} AND w2.weight >= {mw} "
        "RETURN m.bodyId AS mid, sum(w2.weight) AS w_out"
    ) if two_hop else None

    # requests.post creates and closes its own Session per call, so workers share nothing.
    # If a shared Session is ever introduced, create one per worker.
    if not two_hop:
        direct, derr = _try_cypher(q_direct, ds)
        rows_in, ierr, rows_out, oerr = [], None, [], None
    else:
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="neuprint-path") as ex:
            f_direct = ex.submit(_try_cypher, q_direct, ds)
            f_in = ex.submit(_try_cypher, q_in, ds)
            f_out = ex.submit(_try_cypher, q_out, ds)
            direct, derr = f_direct.result()
            rows_in, ierr = f_in.result()
            rows_out, oerr = f_out.result()

    # If every query failed there is no answer at all: raise instead of returning text
    # that reads like one.
    # A 2-hop result needs both halves, so one failed half plus a failed 1-hop leaves nothing.
    if derr and (not two_hop or ierr or oerr):
        raise _abstain("run any neuPrint path query", derr)
    if derr:
        out.append(f"\n[1-hop direct] query failed, no verdict (not an absence): {derr}")
    else:
        direct, dqty = _capn(direct, limit)
        out.append(f"\n[1-hop direct] {dqty}")
        for r in direct:
            out.append(f"  w={r['weight']:>5}  {r['sa']} -> {r['sb']}")

    if two_hop:
        # If either side failed the join is half-empty, so no 2-hop conclusion is possible.
        terr = " ; ".join(x for x in (ierr, oerr) if x)
        if terr:
            out.append(f"\n[2-hop intermediates] query failed, no verdict (not an absence): {terr}")
        else:
            w_out_of = {r["mid"]: r["w_out"] for r in rows_out}
            two = [
                {"mid": r["mid"], "mtype": r.get("mtype"),
                 "w_in": r["w_in"], "w_out": w_out_of[r["mid"]]}
                for r in rows_in if r["mid"] in w_out_of
            ]
            two.sort(key=lambda r: (-(r["w_in"] + r["w_out"]), r["mid"]))
            two, tqty = _capn(two, limit)
            out.append(f"\n[2-hop intermediates] {tqty}")
            for r in two:
                out.append(
                    f"  via bodyId={r['mid']} type={r.get('mtype')}  "
                    f"(in w={r['w_in']}, out w={r['w_out']})"
                )
    return "\n".join(out)


# ============================================================================
# 5) Common partners
# ============================================================================
@mcp.tool()
def common_partners(
    body_ids: str,
    direction: str = "downstream",
    min_weight: int = 3,
    min_sources: int = 2,
    limit: int = 50,
    dataset: str = "",
) -> str:
    """Partners shared by several neurons: common targets (convergence) or common inputs.
    Example: give the bodyIds of several sensory neurons to find the relay neurons they
    all converge on.
    - body_ids: comma-separated bodyIds, e.g. "111,222,333"
    - direction: 'downstream' (shared targets) or 'upstream' (shared inputs)
    - min_sources: report a partner only if at least this many input neurons connect to it
    Returns partner bodyId/type, n_sources (how many inputs connect) and total weight."""
    bad = _bad_choice("direction", direction, ("downstream", "upstream")) or _bad_limit(limit)
    if bad:
        return bad
    ids = [_body_id(x, "body_ids") for x in re.split(r"[,\s]+", body_ids.strip()) if x]
    id_list = "[" + ",".join(str(i) for i in ids) + "]"
    if direction == "upstream":
        pat = "(p:Neuron)-[w:ConnectsTo]->(a:Neuron)"
    else:
        pat = "(a:Neuron)-[w:ConnectsTo]->(p:Neuron)"
    q = (
        f"MATCH {pat} WHERE a.bodyId IN {id_list} AND w.weight >= {int(min_weight)} "
        "WITH p, count(DISTINCT a) AS n_sources, sum(w.weight) AS total "
        f"WHERE n_sources >= {int(min_sources)} "
        "RETURN p.bodyId AS bodyId, p.type AS type, n_sources, total "
        f"ORDER BY n_sources DESC, total DESC LIMIT {int(limit) + 1}"
    )
    rows = _cypher(q, dataset or None)
    if not rows:
        return f"No common {direction} partners (n_sources>={min_sources})."
    rows, qty = _capn(rows, limit)
    out = [f"Common {direction} partners: {qty} (of {len(ids)} inputs)"]
    for r in rows:
        out.append(
            f"  n={r['n_sources']}  total_w={r['total']:>5}  "
            f"bodyId={r['bodyId']}  type={r.get('type')}"
        )
    return "\n".join(out)


# ============================================================================
# 6) ROI distribution of one neuron
# ============================================================================
@mcp.tool()
def neuron_rois(body_id: str, dataset: str = "") -> str:
    """Pre (output) and post (input) synapse counts of one neuron in each ROI.
    Use it to localize where a neuron receives and sends synapses. body_id: a bodyId.
    The rows are NESTED: neuPrint roiInfo lists parent ROIs (CX) and their children
    (EB, PB) together, so summing the rows inflates the total several-fold. Use the
    neuron's own n.pre / n.post for totals; the tool prints them, and the inflation
    factor, at the top."""
    rows = _cypher(
        f"MATCH (n:Neuron) WHERE n.bodyId = {_body_id(body_id, 'body_id')} "
        "RETURN n.type AS type, n.instance AS instance, n.roiInfo AS roiInfo, "
        "n.pre AS pre, n.post AS post",
        dataset or None,
    )
    if not rows:
        return f"No neuron with bodyId={body_id}."
    r = rows[0]
    try:
        info = _parse_roiinfo(r.get("roiInfo"))
    except ValueError as e:
        return (f"bodyId={body_id}  type={r.get('type')}  instance={r.get('instance')}\n"
                f"Could not read the ROI distribution: {e}. (This does not mean the neuron has "
                f"no ROIs. Totals n.pre={r.get('pre')} n.post={r.get('post')}; inspect the raw "
                f"value with custom_cypher.)")
    out = [f"bodyId={body_id}  type={r.get('type')}  instance={r.get('instance')}"]

    n_pre, n_post = r.get("pre"), r.get("post")
    s_pre = sum((c or {}).get("pre") or 0 for c in info.values())
    s_post = sum((c or {}).get("post") or 0 for c in info.values())
    out.append(
        f"Total synapses (neuron properties n.pre/n.post): "
        f"pre={n_pre if n_pre is not None else 'unknown'}  "
        f"post={n_post if n_post is not None else 'unknown'}   <- use this line for totals"
    )
    ratio = []
    for label, s, tot in (("pre", s_pre, n_pre), ("post", s_post, n_post)):
        ratio.append(f"{label} {s}={s / tot:.1f}x" if tot else f"{label} {s}")
    out.append(
        "Warning: the table below is nested and must not be summed; parent ROIs (CX) count "
        f"their children (EB, PB) again. Row sums are {' / '.join(ratio)} the totals above."
    )

    def _n(c, k):
        return (c or {}).get(k) or 0

    ranked = sorted(info.items(), key=lambda kv: _n(kv[1], "pre") + _n(kv[1], "post"), reverse=True)
    out.append("Synapses per ROI (pre=output, post=input):")
    for roi, c in ranked:
        out.append(f"  {roi:<24} pre={_n(c, 'pre'):>5}  post={_n(c, 'post'):>5}")
    return "\n".join(out)


# ============================================================================
# 7) Read-only Cypher escape hatch
# ============================================================================
@mcp.tool()
def custom_cypher(cypher: str, dataset: str = "") -> str:
    """Run any read-only Cypher query on neuPrint (expert escape hatch), for questions the
    other tools cannot express (shortestPath, complex aggregation, ...).
    Write clauses (CREATE/DELETE/SET/MERGE/REMOVE/DROP/...) are rejected; the same words
    inside string literals or comments are allowed (`WHERE n.type='DELETE'` is a read).
    Shows at most 200 rows; any single value longer than 2,000 characters is cut and its
    full length stated.
    Schema: (:Neuron{bodyId,type,instance,status,pre,post,roiInfo,<ROI>:bool})
            -[:ConnectsTo{weight,roiInfo}]->(:Neuron)"""
    if _is_write_cypher(cypher):
        return "Rejected: write Cypher is not allowed (read-only server)."
    rows = _cypher(cypher, dataset or None)
    if not rows:
        return "No results (0 rows)."
    head = rows[:200]
    out = [f"{len(rows)} rows (showing at most 200):"]
    for r in head:
        out.append("  " + json.dumps(_trim_row(r), ensure_ascii=False, default=str))
    return "\n".join(out)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
