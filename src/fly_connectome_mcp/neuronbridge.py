"""
NeuronBridge MCP server: precomputed EM <-> light-microscopy matches from Janelia
NeuronBridge (https://neuronbridge.janelia.org). No authentication, read-only.

Answers "which GAL4 / split-GAL4 driver lines label this EM neuron (bodyId)?" and the
reverse, "which EM neurons does this driver line match?", plus how a split-GAL4 line was
built and whether a stock exists.

Backend: the public NeuronBridge data bucket (S3 REST, no auth)
    https://janelia-neuronbridge-data-prod.s3.amazonaws.com/
      current.txt                        data version (e.g. v3_10_0)
      <ver>/config.json                  stores, libraries, thumbnail URL prefixes
      <ver>/DATA_NOTES.md                release notes
      <ver>/metadata/by_body/<id>.json   EM body -> per-dataset entry, cell type, result files
      <ver>/metadata/by_line/<name>.json LM line -> sample images
      <ver>/metadata/cdsresults/<file>   Color Depth MIP matches (both directions)
      <ver>/metadata/pppmresults/<file>  PatchPerPix matches (EM -> LM, some EM libraries only)

Pitfalls confirmed against data version v3_10_0:
  - The same integer bodyId resolves to DIFFERENT neurons in different EM datasets
    (12191 = MANC GFC1, male CNS brain AVLP577, VNC v0.5 pct_10228). Always fix `dataset`.
  - PPPM exists only for hemibrain and VNC v0.5, not for MANC v1.2.1 or male CNS (404).
    The path comes from files.PPPMResults in by_body, not from the id.
  - normalizedScore 50000 is a saturation ceiling. CDM is a ranker, not a verdict;
    the final call is made by looking at the images.
  - Split-GAL4 Omnibus Broad (SS, IS) lines are included since 2026-01 and push Gen1 lines
    down the ranking. IS lines are initial-split screen combinations, not stocks, and only
    the curated split lines are guaranteed to be at Bloomington.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests
from mcp.server.fastmcp import FastMCP

from . import __version__

BUCKET = "https://janelia-neuronbridge-data-prod.s3.amazonaws.com"
mcp = FastMCP("neuronbridge")

_S = requests.Session()
_S.headers["User-Agent"] = f"fly-connectome-mcp/{__version__} (read-only)"
_CACHE: dict[str, Any] = {}
# Match result files are large (hundreds of KB each). Keep only the most recent ones so a
# long-running server does not grow without bound.
_META_CACHE: "OrderedDict[str, Any]" = OrderedDict()
_META_CACHE_MAX = 64
_LOCK = threading.Lock()
_VERSION_TTL = 6 * 3600  # re-read current.txt so a new data release is picked up

# EM dataset alias -> substring of libraryName (case-insensitive)
_EM_ALIAS = {
    "manc": "FlyEM_MANC_v1.2.1",
    "hemibrain": "FlyEM_Hemibrain_v1.2.1",
    "flywire": "FlyWire_FAFB_v783_realign",
    "fafb": "FlyWire_FAFB_v783_realign",
    "banc": "FlyWire_BANC_v626",
    "male-cns": "FlyEM_Male_CNS",  # spans the Brain and VNC libraries
    "male-cns-brain": "FlyEM_Male_CNS_Brain_v0.9",
    "male-cns-vnc": "FlyEM_Male_CNS_VNC_v0.9",
    "vnc0.5": "FlyEM_VNC_v0.5",
}
_SPLIT_RE = re.compile(r"^(SS|IS|MB|OL|LH|SM|DN)\d+", re.I)
_LINE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_GENDER = {"": "", "m": "m", "male": "m", "f": "f", "female": "f"}
_AREA = {"": "", "brain": "Brain", "vnc": "VNC"}
_LIBRARY = ("all", "split", "gen1")


class _BadArg(ValueError):
    pass


def _check(gender: str = "", library: str = "all", area: str = "", top: int | None = None) -> tuple[str, str]:
    """Validate filter values. An invalid filter value would otherwise give an empty result
    that reads like "no matches"."""
    g = _GENDER.get((gender or "").strip().lower())
    if g is None:
        raise _BadArg(f"gender={gender!r} is not valid: use 'm' or 'f' (or leave empty).")
    if library not in _LIBRARY:
        raise _BadArg(f"library={library!r} is not valid: use one of {', '.join(_LIBRARY)}.")
    a = _AREA.get((area or "").strip().lower())
    if a is None:
        raise _BadArg(f"area={area!r} is not valid: use 'Brain' or 'VNC' (or leave empty).")
    if top is not None and top < 1:
        raise _BadArg(f"top={top} is not valid: use 1 or more.")
    return g, a


def _check_line(line: str) -> str:
    nm = (line or "").strip()
    if not _LINE_RE.match(nm) or ".." in nm:
        raise _BadArg(f"{line!r} is not a driver line name (e.g. R68B06, VT022290, SS46709).")
    return nm


# ---------------------------------------------------------------------------
# Low-level access
# ---------------------------------------------------------------------------
def _get_retry(url: str, timeout: int = 60, tries: int = 3) -> requests.Response:
    """S3 occasionally drops keep-alive connections (2 of 196 requests in one batch);
    retry briefly."""
    last: Exception | None = None
    for i in range(tries):
        try:
            return _S.get(url, timeout=timeout)
        except requests.exceptions.ConnectionError as e:
            # Do not close the shared Session here: other worker threads are using it.
            last = e
            time.sleep(0.5 * (i + 1))
    raise last  # type: ignore[misc]


def _abstain(src: str, e: Exception) -> RuntimeError:
    """A lookup that could not run is raised as an error. Returned as text, an agent
    would read it as an answer."""
    return RuntimeError(f"No verdict: could not query {src} (this is not an absence): {type(e).__name__}: {e}")


def _version() -> str:
    now = time.time()
    if "ver" not in _CACHE or now - _CACHE.get("ver_at", 0) > _VERSION_TTL:
        r = _get_retry(f"{BUCKET}/current.txt", timeout=30)
        r.raise_for_status()
        ver = r.text.strip()
        with _LOCK:
            if _CACHE.get("ver") not in (None, ver):  # new release: drop everything from the old one
                _META_CACHE.clear()
                _CACHE.pop("config", None)
            _CACHE["ver"], _CACHE["ver_at"] = ver, now
    return _CACHE["ver"]


def _meta(path: str) -> dict | None:
    """metadata/<path> as JSON; None on 404 (absence and error are kept apart)."""
    with _LOCK:
        if path in _META_CACHE:
            _META_CACHE.move_to_end(path)
            return _META_CACHE[path]
    r = _get_retry(f"{BUCKET}/{_version()}/metadata/{path}", timeout=90)
    if r.status_code == 404:
        val = None
    else:
        r.raise_for_status()
        val = r.json()
    with _LOCK:
        _META_CACHE[path] = val
        while len(_META_CACHE) > _META_CACHE_MAX:
            _META_CACHE.popitem(last=False)
    return val


def _clear_cache() -> None:
    _CACHE.clear()
    _META_CACHE.clear()


def _config() -> dict:
    if "config" not in _CACHE:
        r = _get_retry(f"{BUCKET}/{_version()}/config.json", timeout=30)
        r.raise_for_status()
        _CACHE["config"] = r.json()
    return _CACHE["config"]


def _thumb(files: dict) -> str:
    """Absolute CDM thumbnail URL (store prefix from config.json + relative path)."""
    store = (files or {}).get("store")
    rel = (files or {}).get("CDMThumbnail")
    if not store or not rel:
        return ""
    try:
        cfg = _config()
    except requests.RequestException:
        return "(thumbnail URL unavailable: config.json could not be read)"
    pref = cfg.get("stores", {}).get(store, {}).get("prefixes", {}).get("CDMThumbnail", "")
    return pref + rel


def _match_dataset(lib: str, dataset: str) -> bool:
    if not dataset:
        return True
    needle = _EM_ALIAS.get(dataset.lower(), dataset)
    return needle.lower() in lib.lower()


def _body_entries(body_id: str, dataset: str) -> tuple[list[dict], str | None]:
    """by_body lookup -> (entries filtered by dataset, message). A message explains 0 entries."""
    bid = str(body_id).strip()
    if not (bid.isascii() and bid.isdigit()):
        return [], f"bodyId must be an integer: {body_id!r}"
    d = _meta(f"by_body/{bid}.json")
    if d is None:
        return [], f"bodyId {bid}: not in NeuronBridge (no by_body entry in any EM dataset)."
    allr = d.get("results", [])
    res = [x for x in allr if _match_dataset(x.get("libraryName", ""), dataset)]
    if not res:
        libs = ", ".join(sorted({x.get("libraryName", "") for x in allr}))
        return [], f"bodyId {bid}: not in dataset='{dataset}'. Libraries where this id resolves: {libs}"
    return res, None


def _lib_class(lib: str, name: str) -> str:
    if "Split-GAL4" in lib or _SPLIT_RE.match(name or ""):
        return "split"
    return "gen1"


def _avail(lib: str, name: str) -> str:
    """Stock availability hint from the library name only (check the stock center separately)."""
    n = (name or "").upper()
    if n.startswith("IS"):
        return "IS (screen combination, not a stock)"
    if lib == "FlyLight Split-GAL4 Drivers":
        return "curated split (orderable at BDSC)"
    if "Omnibus" in lib:
        return "omnibus (check stock)"
    if "MCFO" in lib:
        return "Gen1 (hemidriver candidate)"
    return "-"


def _filter_samples(rows: list[dict], gender: str, library: str) -> list[dict]:
    """Filter SAMPLES before ranking lines. Filtering after de-duplication would drop a line
    whose best sample is the wrong sex even when it has a good sample of the right sex."""
    if gender:
        rows = [x for x in rows if (x.get("image") or {}).get("gender") == gender]
    if library != "all":
        rows = [x for x in rows if _lib_class((x.get("image") or {}).get("libraryName", ""),
                                              (x.get("image") or {}).get("publishedName")) == library]
    return rows


def _dedupe_by_line(results: list[dict], score_key: str, reverse: bool) -> list[dict]:
    """Keep the best sample per line and rank lines, not samples."""
    best: dict[str, dict] = {}
    for x in results:
        nm = (x.get("image") or {}).get("publishedName")
        sc = x.get(score_key)
        if sc is None or not nm:
            continue
        if nm not in best or (sc > best[nm][score_key] if reverse else sc < best[nm][score_key]):
            best[nm] = x
    rows = list(best.values())
    rows.sort(key=lambda x: x[score_key], reverse=reverse)
    return rows


# ---------------------------------------------------------------------------
# 1) Data version and libraries
# ---------------------------------------------------------------------------
@mcp.tool()
def nb_status() -> str:
    """[read-only] NeuronBridge data version, EM/LM libraries (searchable CDM counts) and
    the head of the latest release notes. Call once before the first query to see which
    EM dataset aliases are available.
    Aliases: manc, hemibrain, flywire, banc, male-cns(-brain|-vnc), vnc0.5"""
    try:
        ver = _version()
        cfg = _config()
        rn = _S.get(f"{BUCKET}/{ver}/DATA_NOTES.md", timeout=30)
        rn.raise_for_status()
        notes = rn.text
    except requests.RequestException as e:
        raise _abstain("the NeuronBridge bucket", e) from e
    out = [f"NeuronBridge data version: {ver}", ""]
    for store, s in cfg.get("stores", {}).items():
        cs = s.get("customSearch", {})
        out.append(f"* {store} ({s.get('anatomicalArea')}, "
                   f"{cfg['anatomicalAreas'][s['anatomicalArea']]['alignmentSpace']})")
        out.append("  EM: " + " | ".join(f"{l['name']}={l['count']:,}" for l in cs.get("emLibraries", [])))
        out.append("  LM: " + " | ".join(f"{l['name']}={l['count']:,}" for l in cs.get("lmLibraries", [])))
    out.append("")
    out.append("dataset alias -> libraryName:")
    for k, v in _EM_ALIAS.items():
        out.append(f"  {k:15s} {v}")
    out.append("")
    out.append("Head of DATA_NOTES.md:")
    out.append(notes[:1200])
    if len(notes) > 1200:
        out.append(f"... (first 1,200 of {len(notes):,} characters; full notes at {BUCKET}/{ver}/DATA_NOTES.md)")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 2) Resolve a bodyId
# ---------------------------------------------------------------------------
@mcp.tool()
def resolve_body(body_id: str, dataset: str = "") -> str:
    """[read-only] Which NeuronBridge EM datasets an EM bodyId resolves in, and to what neuron.
    The same integer is a different neuron in each dataset: read libraryName in the result,
    then call em_to_lm with that dataset fixed.
    Returns library, publishedName, cell type, area, sex, and whether CDS/PPPM results exist.
    - body_id: integer string, e.g. "11581", "636798093"
    - dataset: alias or libraryName substring; empty = all"""
    body_id = str(body_id).strip()
    try:
        res, err = _body_entries(body_id, dataset)
    except requests.RequestException as e:
        raise _abstain("NeuronBridge", e) from e
    if err:
        return err
    out = [f"bodyId {body_id}: resolves in {len(res)} dataset(s) (data {_version()})"]
    for x in res:
        f = x.get("files", {})
        out.append(
            f"- {x.get('libraryName')}  {x.get('publishedName')}\n"
            f"    type={x.get('neuronType') or '-'}  instance={x.get('neuronInstance') or '-'}  "
            f"area={x.get('anatomicalArea')}  sex={x.get('gender')}  "
            f"CDS={'yes' if f.get('CDSResults') else 'no'}  PPPM={'yes' if f.get('PPPMResults') else 'no'}\n"
            f"    CDM thumbnail: {_thumb(f) or '-'}"
        )
    if len(res) > 1 and not dataset:
        out.append("Warning: this number exists in several datasets; always pass dataset to em_to_lm.")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 3) EM -> LM
# ---------------------------------------------------------------------------
def _em_to_lm_rows(body_id: str, dataset: str, method: str) -> tuple[list[dict], dict, str | None]:
    res, err = _body_entries(body_id, dataset)
    if err:
        return [], {}, err
    if len(res) > 1:
        libs = ", ".join(x["libraryName"] for x in res)
        return [], {}, f"bodyId {body_id}: dataset='{dataset}' spans several libraries ({libs}). Narrow it to one."
    em = res[0]
    f = em.get("files", {})
    key = "PPPMResults" if method == "pppm" else "CDSResults"
    sub = "pppmresults" if method == "pppm" else "cdsresults"
    if not f.get(key):
        return [], em, (f"{em['libraryName']} {em['publishedName']}: no {method.upper()} result file "
                        f"({method.upper()} was not computed for this EM library).")
    d = _meta(f"{sub}/{f[key]}")
    if d is None:  # metadata points at a missing file: a bucket inconsistency, not an absence
        raise RuntimeError(f"No verdict: NeuronBridge {method.upper()} result file is missing "
                           f"(this is not an absence): 404 {f[key]}")
    return d.get("results", []), em, None


@mcp.tool()
def em_to_lm(
    body_id: str,
    dataset: str,
    method: str = "cds",
    library: str = "all",
    gender: str = "",
    min_score: float = 0,
    top: int = 25,
) -> str:
    """[read-only] Rank LM driver lines that label an EM neuron (precomputed matches,
    one row per line).
    - body_id: EM bodyId (integer string). dataset: alias (manc, hemibrain, flywire, banc,
      male-cns-brain, male-cns-vnc, vnc0.5). Required: the same number is a different
      neuron in each dataset.
    - method: "cds" (Color Depth MIP, normalizedScore, higher is better, 50000 = saturated)
      or "pppm" (PatchPerPix, pppmScore, higher is better; hemibrain and vnc0.5 only).
    - library: "all" | "split" (built split-GAL4 such as SS/IS) | "gen1" (GMR R../VT..,
      hemidriver candidates).
    - gender: "m" or "f" to filter LM samples by sex.
    - min_score, top: cutoffs. The header states both the total line count and how many are shown.
    Columns: rank, line, score, matchingPixels, sex, library, availability hint, slideCode,
    mirrored, thumbnail URL. The availability hint is inferred from the library name only:
    "FlyLight Split-GAL4 Drivers" are curated lines at Bloomington; "Omnibus Broad" includes
    raw/rescreen lines whose stock status must be checked (see split_availability).
    The score ranks; it does not decide. IS lines are not stocks. Look at the images."""
    method = method.lower()
    if method not in ("cds", "pppm"):
        return "method must be cds or pppm."
    try:
        gender, _ = _check(gender, library, top=top)
    except _BadArg as e:
        return str(e)
    body_id = str(body_id).strip()
    try:
        rows, em, err = _em_to_lm_rows(body_id, dataset, method)
    except requests.RequestException as e:
        raise _abstain("NeuronBridge", e) from e
    if err:
        return err
    score_key = "pppmScore" if method == "pppm" else "normalizedScore"
    lines = _dedupe_by_line(_filter_samples(rows, gender, library), score_key, reverse=True)
    if min_score:
        lines = [x for x in lines if x[score_key] >= min_score]
    total = len(lines)
    shown = lines[:top]
    hdr = (f"{em['libraryName']} {em['publishedName']} (type={em.get('neuronType') or '-'}) - "
           f"{method.upper()} matches: {len(rows)} samples -> {total} lines, showing {len(shown)} "
           f"(data {_version()})")
    out = [hdr, "rank | line | score | px | sex | library | availability | slideCode | mirrored | thumbnail"]
    for i, x in enumerate(shown, 1):
        im = x["image"]
        px = x.get("matchingPixels", "-")
        out.append(
            f"{i} | {im.get('publishedName')} | {x[score_key]:.0f} | {px} | {im.get('gender')} | "
            f"{im.get('libraryName')} | {_avail(im.get('libraryName', ''), im.get('publishedName'))} | "
            f"{im.get('slideCode')} | {'Y' if x.get('mirrored') else 'N'} | {_thumb(im.get('files', {})) or '-'}"
        )
    if method == "cds" and shown and shown[0][score_key] >= 50000:
        out.append("Note: 50000 is the saturation ceiling; order within it is meaningless. "
                   "Compare matchingPixels and the images.")
    return "\n".join(out)


@mcp.tool()
def rank_of_lines(body_id: str, dataset: str, lines: str, method: str = "cds") -> str:
    """[read-only] Where specific driver lines rank in this EM neuron's match list.
    Use it to recheck whether lines chosen earlier are still near the top in the
    current data version.
    - lines: comma-separated, e.g. "R68B06,VT022290,SS46709"
    Returns line, rank/total and score, or that the line is absent from the list."""
    method = method.lower()
    if method not in ("cds", "pppm"):
        return "method must be cds or pppm."
    body_id = str(body_id).strip()
    try:
        rows, em, err = _em_to_lm_rows(body_id, dataset, method)
    except requests.RequestException as e:
        raise _abstain("NeuronBridge", e) from e
    if err:
        return err
    score_key = "pppmScore" if method == "pppm" else "normalizedScore"
    ranked = _dedupe_by_line(rows, score_key, reverse=True)
    idx = {x["image"]["publishedName"]: (i + 1, x[score_key]) for i, x in enumerate(ranked)}  # names guaranteed by _dedupe_by_line
    out = [f"{em['libraryName']} {em['publishedName']} - ranked among {len(ranked)} "
           f"{method.upper()} lines (data {_version()})"]
    for nm in [s.strip() for s in lines.split(",") if s.strip()]:
        if nm in idx:
            r, sc = idx[nm]
            out.append(f"- {nm}: rank {r} / {len(ranked)}  score {sc:.0f}")
        else:
            out.append(f"- {nm}: not in the list (no sample of it among the {method.upper()} "
                       f"matches in this data version)")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 4) Batch EM -> LM
# ---------------------------------------------------------------------------
@mcp.tool()
def batch_em_to_lm(body_ids: str, dataset: str, top: int = 3, library: str = "all", gender: str = "") -> str:
    """[read-only] Many bodyIds at once: the top `top` lines (per line) for each neuron.
    - body_ids: integers separated by commas, spaces or newlines (max 300). dataset required.
    Failed ids are listed with their reasons ABOVE the table, so a partial result is never
    presented as complete. Columns: bodyId, type, rank, line, score, library, availability,
    sex, line count. The table is TSV and pastes straight into a spreadsheet."""
    try:
        gender, _ = _check(gender, library, top=top)
    except _BadArg as e:
        return str(e)
    ids = list(dict.fromkeys(s for s in re.split(r"[\s,;]+", body_ids.strip()) if s))  # dedupe, keep order
    if not ids:
        return "body_ids is empty."
    if len(ids) > 300:
        return f"{len(ids)} ids: at most 300 per call."
    score_key = "normalizedScore"

    def one(bid: str):
        try:
            rows, em, err = _em_to_lm_rows(bid, dataset, "cds")
            if err:
                return bid, None, err
            lines = _dedupe_by_line(_filter_samples(rows, gender, library), score_key, reverse=True)
            return bid, (em, len(lines), lines[:top]), None
        except (requests.RequestException, RuntimeError) as e:
            return bid, None, f"No verdict (not an absence): {type(e).__name__}: {e}"

    with ThreadPoolExecutor(6) as ex:
        results = list(ex.map(one, ids))
    fails = [(b, e) for b, r, e in results if e]
    if fails and len(fails) == len(ids) and all(e.startswith("No verdict") for _, e in fails):
        raise RuntimeError(f"No verdict: no NeuronBridge lookup in the batch succeeded "
                           f"(this is not an absence): {fails[0][1]}")
    try:
        ver = _version()
    except requests.RequestException as e:
        raise _abstain("NeuronBridge", e) from e
    out = [f"Batch EM->LM: {len(ids)} requested, {len(ids) - len(fails)} ok, {len(fails)} failed "
           f"(dataset={dataset}, data {ver})"]
    for b, e in fails:
        out.append(f"FAILED {b}: {e}")
    if any(r and r[2] and r[2][0][score_key] >= 50000 for _, r, _e in results):
        out.append("Note: 50000 is the CDM saturation ceiling; order among saturated lines is meaningless.")
    out.append("bodyId\ttype\trank\tline\tscore\tlibrary\tavailability\tsex\tn_lines")
    for b, r, e in results:
        if e:
            continue
        em, n, tops = r
        for i, x in enumerate(tops, 1):
            im = x["image"]
            out.append(f"{b}\t{em.get('neuronType') or '-'}\t{i}\t{im.get('publishedName')}\t"
                       f"{x[score_key]:.0f}\t{im.get('libraryName')}\t"
                       f"{_avail(im.get('libraryName', ''), im.get('publishedName'))}\t{im.get('gender')}\t{n}")
        if not tops:
            out.append(f"{b}\t{em.get('neuronType') or '-'}\t-\t(0 after filters)\t\t\t\t\t{n}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 5) LM line -> samples, EM
# ---------------------------------------------------------------------------
@mcp.tool()
def split_line_info(line: str, area: str = "") -> str:
    """[read-only] NeuronBridge sample images of a driver line (R.., VT.., SS.., IS..):
    area (Brain/VNC), sex, slideCode, library and thumbnail URL. Use it to see which areas
    a line has samples for, whether it is IS (not a stock) or SS, and where the images are.
    AD/DBD hemidrivers and stock numbers are not here: use split_availability."""
    try:
        nm = _check_line(line)
        _, area = _check(area=area)
    except _BadArg as e:
        return str(e)
    try:
        d = _meta(f"by_line/{nm}.json")
    except requests.RequestException as e:
        raise _abstain("NeuronBridge", e) from e
    if d is None:
        return f"{nm}: no NeuronBridge by_line entry (typo, or the line is not included)."
    res = d.get("results", [])
    if area:
        res = [x for x in res if (x.get("anatomicalArea") or "").lower() == area.lower()]
    kind = ("split-GAL4 (IS = initial split screen combination, not a stock)" if nm.upper().startswith("IS")
            else "split-GAL4 stable split" if _SPLIT_RE.match(nm) else "Gen1 GAL4 (hemidriver candidate)")
    out = [f"{nm} - {kind}, {len(res)} samples{' (area=' + area + ')' if area else ''} (data {_version()})"]
    for x in res:
        out.append(f"- {x.get('anatomicalArea')} {x.get('gender')} {x.get('slideCode')} {x.get('objective')} "
                   f"[{x.get('libraryName')}] {_thumb(x.get('files', {})) or '-'}")
    return "\n".join(out)


@mcp.tool()
def lm_to_em(line: str, area: str = "", dataset: str = "", top: int = 20, max_images: int = 8) -> str:
    """[read-only] Which EM neurons a driver line matches (reverse direction). Collects the
    CDS results of each of the line's sample images and ranks EM bodies by their best score.
    - area: "Brain" or "VNC" (recommended: brain and VNC use different alignment spaces)
    - dataset: filter by EM alias, e.g. "manc"; empty = all
    - max_images: one request per sample image; defaults to 8 (the header states the total).
      Samples are taken in the order NeuronBridge lists them, not by quality, so a low
      max_images can miss the best match; raise it when the line has many samples.
    Returns EM library, publishedName, type, score and which sample produced it."""
    try:
        nm = _check_line(line)
        _, area = _check(area=area, top=top)
    except _BadArg as e:
        return str(e)
    if max_images < 1:
        return f"max_images={max_images} is not valid: use 1 or more."
    if dataset and dataset.lower() not in _EM_ALIAS and "_" not in dataset:
        return (f"dataset={dataset!r} is not a known alias ({', '.join(_EM_ALIAS)}) "
                f"or a libraryName substring such as FlyEM_MANC.")
    try:
        d = _meta(f"by_line/{nm}.json")
        if d is None:
            return f"{nm}: no by_line entry."
        imgs = d.get("results", [])
        if area:
            imgs = [x for x in imgs if (x.get("anatomicalArea") or "").lower() == area.lower()]
        used = imgs[:max_images]
        best: dict[str, dict] = {}
        missing = 0
        for im in used:
            cf = im.get("files", {}).get("CDSResults")
            if not cf:
                missing += 1
                continue
            r = _meta(f"cdsresults/{cf}")
            if r is None:
                missing += 1
                continue
            for x in r.get("results", []):
                emi = x.get("image", {})
                if dataset and not _match_dataset(emi.get("libraryName", ""), dataset):
                    continue
                k = (emi.get("libraryName"), emi.get("publishedName"))
                sc = x.get("normalizedScore") or 0
                if k not in best or sc > best[k]["score"]:
                    best[k] = {"score": sc, "em": emi, "from": im.get("slideCode"), "px": x.get("matchingPixels")}
    except requests.RequestException as e:
        raise _abstain("NeuronBridge", e) from e
    ranked = sorted(best.values(), key=lambda v: -v["score"])
    out = [f"{nm} -> EM: used {len(used)} of {len(imgs)} samples (no results: {missing}), "
           f"showing {min(top, len(ranked))} of {len(ranked)} EM bodies"
           f"{', dataset=' + dataset if dataset else ''} (data {_version()})"]
    for i, v in enumerate(ranked[:top], 1):
        e = v["em"]
        out.append(f"{i} | {e.get('libraryName')} | {e.get('publishedName')} | type={e.get('neuronType') or '-'} | {v['score']:.0f} | "
                   f"px={v['px']} | sample {v['from']} | {_thumb(e.get('files', {})) or '-'}")
    if len(imgs) > len(used):
        out.append(f"Note: {len(imgs) - len(used)} samples were not examined; raise max_images to include them.")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 6) Split line availability: SS/IS -> AD/DBD hemidrivers -> stocks (FlyBase Chado)
# ---------------------------------------------------------------------------
# Hemidriver composition is outside NeuronBridge:
#   curated lines (FlyLight Split-GAL4 Drivers) -> splitgal4.janelia.org line page (GET)
#   Omnibus raw/rescreen SS and IS              -> flylight-raw.janelia.org raw_summary.cgi (POST)
# Both print "AD <fragment>-p65ADZp ... DBD <fragment>-ZpGdbd in attP2".
# Stocks come from the public FlyBase Chado PostgreSQL (no auth), matched by genotype substring.
_SPLITGAL4_VIEW = "https://splitgal4.janelia.org/cgi-bin/view_splitgal4_imagery.cgi"
_RAW_SUMMARY = "https://flylight-raw.janelia.org/cgi-bin/raw_summary.cgi"
_HEMI_RE = re.compile(r"\b(AD|DBD)\s+(R\d{2}[A-H]\d{2}|VT\d{6}|[A-Za-z0-9_.-]+?)\s*-\s*(p65AD|ZpG)", re.I)
_GENO_RE = re.compile(r"Genotype\s+(.+?)\s+(?:Projections|Fly Core|Grade|$)", re.I)
_CHADO = dict(host="chado.flybase.org", dbname="flybase", user="flybase")
_TAG_RE = re.compile(r"<[^>]+>")


def _page_text(r: requests.Response) -> str:
    return re.sub(r"\s+", " ", _TAG_RE.sub(" ", r.text))


def _resolve_hemidrivers(line: str) -> tuple[dict | None, str]:
    """-> ({'ad','dbd','genotype','source'} or None, reason). Tries both Janelia sites in turn."""
    try:
        r = _S.get(_SPLITGAL4_VIEW, params={"line": line}, timeout=60)
        t = _page_text(r)
        src = "splitgal4.janelia.org (curated)"
        if r.status_code != 200 or not ({"AD", "DBD"} <= {m.group(1).upper() for m in _HEMI_RE.finditer(t)}):
            r = _S.post(_RAW_SUMMARY, files={"line": (None, line), "lines": (None, line),
                                             "line_count": (None, "1"), "_gsearch": (None, "Search")},
                        timeout=90)
            r.raise_for_status()
            t = _page_text(r)
            src = "flylight-raw.janelia.org (raw/rescreen)"
    except requests.RequestException as e:
        raise _abstain("the Janelia split-GAL4 sites", e) from e
    found = {k.upper(): v for k, v in ((m.group(1), m.group(2)) for m in _HEMI_RE.finditer(t))}
    if "AD" not in found or "DBD" not in found:
        return None, f"{line}: neither site lists AD/DBD (last checked {src}); cannot determine."
    g = _GENO_RE.search(t)
    return {"ad": found["AD"], "dbd": found["DBD"], "genotype": g.group(1) if g else "", "source": src}, ""


def _chado_stocks(*needles: str, exclude: str = "", limit: int = 20) -> list[tuple[str, str, str]]:
    """Stocks whose genotype contains all needles -> [(center, number, genotype)].
    Raises ImportError if psycopg2 is not installed (optional extra `[stocks]`)."""
    import psycopg2

    cond = " AND ".join("gt.uniquename ILIKE %s" for _ in needles)
    params = [f"%{n}%" for n in needles]
    if exclude:  # filter in SQL, so the row limit applies after excluding combined stocks
        cond += " AND gt.uniquename NOT ILIKE %s"
        params.append(f"%{exclude}%")
    sql = f"""
        SELECT COALESCE(sc.uniquename, '?') AS center, s.name, gt.uniquename
        FROM genotype gt
        JOIN stock_genotype sg ON sg.genotype_id = gt.genotype_id
        JOIN stock s ON s.stock_id = sg.stock_id
        LEFT JOIN stockcollection_stock scs ON scs.stock_id = s.stock_id
        LEFT JOIN stockcollection sc ON sc.stockcollection_id = scs.stockcollection_id
        WHERE {cond} AND s.is_obsolete = false
        ORDER BY s.name LIMIT %s"""
    conn = psycopg2.connect(connect_timeout=20, **_CHADO)
    try:
        cur = conn.cursor()
        cur.execute("SET statement_timeout = 30000")
        cur.execute(sql, tuple(params) + (limit,))
        return [(c.replace("Bloomington Drosophila Stock Center", "BDSC"), n, g) for c, n, g in cur.fetchall()]
    finally:
        conn.close()


@mcp.tool()
def split_availability(line: str) -> str:
    """[read-only] What a split-GAL4 line (SS/IS) is made of and whether a stock exists.
    Resolves the "omnibus (check stock)" hint from em_to_lm. Steps: (1) read the AD/DBD
    hemidrivers from the two Janelia sites (curated, then raw); (2) search FlyBase Chado for
    stocks carrying both fragments (the split itself) and each fragment alone (hemidrivers
    to combine yourself).
    Returns AD and DBD fragments, Janelia genotype, combined stocks (center #number),
    AD-only and DBD-only stocks, and a next step.
    No combined stock means "not found in Chado", not "does not exist"; you can ask the
    stock center by SS code. IS lines are screen combinations, so having no combined stock
    is expected: obtain the two fragments and cross them.
    Stock lookup needs the optional extra: pip install "fly-connectome-mcp[stocks]"."""
    try:
        nm = _check_line(line)
    except _BadArg as e:
        return str(e)
    h, why = _resolve_hemidrivers(nm)
    if h is None:
        return why
    out = [f"{nm} - AD {h['ad']} / DBD {h['dbd']}  (source {h['source']})"]
    if h["genotype"]:
        out.append(f"  Janelia genotype: {h['genotype']}")
    try:
        combo = _chado_stocks(f"{h['ad']}-p65.AD", f"{h['dbd']}-GAL4.DBD")
        ad_only = _chado_stocks(f"{h['ad']}-p65.AD", exclude="GAL4.DBD")
        dbd_only = _chado_stocks(f"{h['dbd']}-GAL4.DBD", exclude="p65.AD")
    except ImportError:
        return "\n".join(out + ['  Stocks: no verdict (not an absence): psycopg2 is not installed. '
                                'Install with pip install "fly-connectome-mcp[stocks]".'])
    except Exception as e:  # one section of a composite answer: keep the hemidrivers already read
        return "\n".join(out + [f"  Stocks: no verdict (not an absence): Chado lookup failed {type(e).__name__}: {e}"])

    def fmt(rows):
        out_rows = [f"    [{c}] #{n}  {g}" for c, n, g in rows] or ["    (not found in Chado)"]
        if len(rows) >= 20:
            out_rows.append("    (first 20 shown; there may be more)")
        return out_rows

    out.append(f"  Combined stocks (AD+DBD together): {len(combo)}")
    out += fmt(combo)
    out.append(f"  AD-only stocks: {len(ad_only)}")
    out += fmt(ad_only)
    out.append(f"  DBD-only stocks: {len(dbd_only)}")
    out += fmt(dbd_only)
    if combo:
        out.append("  -> Order the combined stock.")
    elif ad_only and dbd_only:
        out.append("  -> Obtain the two hemidriver stocks and combine them.")
    else:
        out.append("  -> At least one fragment has no stock: ask Janelia or the stock center by SS code, "
                   "or consider another candidate.")
    return "\n".join(out)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
