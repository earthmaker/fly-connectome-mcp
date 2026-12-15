# fly-connectome-mcp

Two [Model Context Protocol](https://modelcontextprotocol.io) servers that let an AI assistant
(Claude, or any MCP client) answer Drosophila connectomics questions from live data:

| Server | Backend | Answers |
|---|---|---|
| `neuprint-mcp` | [neuPrint](https://neuprint.janelia.org) EM connectomes (hemibrain, MANC, male CNS, optic lobe, BANC, ...) | Who does this neuron talk to? Which interneurons bridge A and B? Where are its synapses? |
| `neuronbridge-mcp` | [NeuronBridge](https://neuronbridge.janelia.org) precomputed EM-LM matches + Janelia split-GAL4 pages + FlyBase Chado | Which GAL4 / split-GAL4 lines label this EM neuron? Which EM neurons does this line match? Is there a stock? |

Everything is read-only. The tools are shaped around circuit-tracing questions rather than
exposing raw queries, and each one states what it did not check, so that an agent does not
turn a failed or truncated lookup into a biological claim.

## Install

With [uv](https://docs.astral.sh/uv/):

```bash
uvx --from fly-connectome-mcp neuprint-mcp        # needs NEUPRINT_TOKEN
uvx --from fly-connectome-mcp neuronbridge-mcp    # no account needed
```

or `pip install fly-connectome-mcp` (add `[stocks]` for the FlyBase stock lookup in
`split_availability`).

neuPrint needs a token: log in at <https://neuprint.janelia.org>, open **Account**, copy the
**Auth Token**.

### Claude Code

```bash
claude mcp add neuronbridge -- uvx --from "fly-connectome-mcp[stocks]" neuronbridge-mcp
claude mcp add neuprint -e NEUPRINT_TOKEN="$NEUPRINT_TOKEN" -- uvx --from fly-connectome-mcp neuprint-mcp
```

### Claude Desktop and other clients

```json
{
  "mcpServers": {
    "neuprint": {
      "command": "uvx",
      "args": ["--from", "fly-connectome-mcp", "neuprint-mcp"],
      "env": { "NEUPRINT_TOKEN": "<your token>", "NEUPRINT_DATASET": "hemibrain:v1.2.1" }
    },
    "neuronbridge": {
      "command": "uvx",
      "args": ["--from", "fly-connectome-mcp[stocks]", "neuronbridge-mcp"]
    }
  }
}
```

Keep the token out of any config file you commit.

## Tools

### neuprint-mcp

| Tool | What it does |
|---|---|
| `list_datasets` | Datasets on the server, their descriptions and ROI names (the exact vocabulary `find_neurons(roi=...)` needs) |
| `find_neurons` | Neurons by type/instance regex, optionally restricted to an ROI or status |
| `neuron_connections` | Upstream or downstream partners of a neuron or a whole cell type, by synapse count |
| `connection_path` | Direct connections and one-intermediate paths between two neurons or cell types |
| `common_partners` | Targets (or inputs) shared by several neurons |
| `neuron_rois` | Synapses of one neuron per ROI, with the true totals |
| `custom_cypher` | Any read-only Cypher; write clauses are rejected |

Environment: `NEUPRINT_TOKEN` (required), `NEUPRINT_SERVER`, `NEUPRINT_DATASET`
(default `hemibrain:v1.2.1`). Every tool also takes `dataset=`.

### neuronbridge-mcp

| Tool | What it does |
|---|---|
| `nb_status` | Data version, EM/LM libraries, release notes |
| `resolve_body` | Which EM datasets a bodyId resolves in, and to which neuron |
| `em_to_lm` | Driver lines ranked for an EM neuron (CDM or PatchPerPix), one row per line |
| `rank_of_lines` | Where given lines rank for an EM neuron in the current data version |
| `batch_em_to_lm` | Top lines for up to 300 bodyIds, as TSV |
| `split_line_info` | Sample images of a line: area, sex, slide code, thumbnails |
| `lm_to_em` | EM neurons matching a driver line |
| `split_availability` | AD/DBD hemidrivers of an SS/IS line and the stocks carrying them |

## Pitfalls the tools guard against

These are the mistakes that produce a plausible wrong answer with no error. Each was found
on real queries and is covered by a test.

- **Two-hop weights multiplied.** Matching `(a)-[w1]->(m)-[w2]->(b)` and grouping by `m`
  sums each weight once per partner on the other side. On hemibrain, EPG -> PEN_a via ExR6
  came out as 85,220 / 88,918 synapses instead of 4,261 / 1,933, and the ranking of
  intermediates changed. `connection_path` aggregates each side separately and joins them.
- **Nested ROIs summed.** neuPrint `roiInfo` lists parent ROIs (CX) together with their
  children (EB, PB). Summing the rows gives about three times the real synapse count.
  `neuron_rois` prints the neuron's own totals and the inflation factor first.
- **A failed query read as "no connection".** When one of several parallel queries fails,
  its section says *query failed* with the reason, and a lookup that could not run at all
  raises an error instead of returning text an agent would read as an answer.
- **Truncation read as completeness.** Every list states whether more rows exist, and long
  values (such as `roiInfo` JSON) are cut with their full length stated.
- **The same bodyId in different datasets.** In NeuronBridge, 12191 is GFC1 in MANC, AVLP577
  in the male CNS brain and another neuron in VNC v0.5. `em_to_lm` requires `dataset`.
- **CDM score taken as a verdict.** `normalizedScore` 50,000 is a saturation ceiling, and IS
  lines are screen combinations rather than stocks. The output says so; look at the images.
- **ROI names are identifiers.** Names such as `b'1(R)` contain an apostrophe. They are
  quoted as identifiers, and a crafted ROI string cannot escape the query.
- **Write keywords inside literals.** `custom_cypher` rejects write clauses in code position
  but allows `WHERE n.type='DELETE'` or comments that mention them. The real barrier is
  neuPrint's read-only server; this gate prevents accidents.

## Tests

```bash
pip install -e ".[test,stocks]"
pytest                    # offline: query gate, failure handling, truncation, parsing
pytest -m live            # against the real services; neuPrint tests need NEUPRINT_TOKEN
```

Live tests use frozen releases (hemibrain v1.2.1, MANC v1.2.3) so their values do not drift.
NeuronBridge values were measured on data version v3_10_0 and may move when Janelia
recomputes matches.

## Data sources and citation

This package only queries public services run by others. Please cite the datasets and tools
you use, for example:

- neuPrint: Plaza et al. (2022) *Front. Neuroinform.* 16:896292, [doi:10.3389/fninf.2022.896292](https://doi.org/10.3389/fninf.2022.896292)
- hemibrain: Scheffer et al. (2020) *eLife* 9:e57443, [doi:10.7554/eLife.57443](https://doi.org/10.7554/eLife.57443)
- NeuronBridge: Clements et al. (2024) *BMC Bioinformatics* 25:114, [doi:10.1186/s12859-024-05732-7](https://doi.org/10.1186/s12859-024-05732-7)
- FlyBase: Öztürk-Çolak et al. (2024) *Genetics* 227:iyad211, [doi:10.1093/genetics/iyad211](https://doi.org/10.1093/genetics/iyad211)

`list_datasets` prints each dataset's own citation text.

## License

MIT
