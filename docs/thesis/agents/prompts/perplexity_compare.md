# Prompt for Perplexity: judge, comparison mode (does the work justify a master's thesis?)

Use with: `CONTRIBUTIONS.md` and the paper's abstract, introduction and related-work sections (copy the text from the compiled PDF or the `.tex` files) pasted below the prompt. Paste everything below the line.

---

You are an independent academic evaluator. Evaluate the work described below against the published research literature and against the expectations of a **master's thesis in electrical/computer engineering** (not a PhD, not a journal-publication standard).

Use only sources you can link. For every paper you name, give the title, authors, venue, year, DOI and a link, and say whether you read the abstract only or the full text. Prefer peer-reviewed work (IEEE, ACM, Springer, Elsevier, Frontiers, MDPI, NeurIPS/MLSys proceedings). Do not invent papers or DOIs; if you cannot find a work, say "not found". Search for work from the last ten years on: Nengo or the Neural Engineering Framework on FPGA, microcontrollers or neuromorphic hardware; spiking-neural-network accelerators on soft cores or RISC-V (including custom instructions); deployment of spiking networks through standard embedded ML runtimes such as TensorFlow Lite for Microcontrollers; verification of spiking-neuron hardware against a reference simulator; characterization of accelerator integration overhead.

Tasks:
1. **Contribution by contribution** (every item in CONTRIBUTIONS.md): (a) classify it as *main contribution*, *minor contribution* or *not a contribution* and say why; (b) list the 2 to 4 closest prior works with the specific difference; (c) novelty verdict: *clearly new*, *incremental*, *already done* (name the work); (d) whether the evidence listed is sufficient for the claim.
2. **Sufficiency for a master's thesis**: judge against these criteria and give a rating for each (strong / adequate / weak): well-defined problem; non-trivial design or implementation work by the student (taking into account that it builds on earlier work of the same research group); rigour of evaluation; comparison with prior work; understanding of limitations. Then an overall verdict: *sufficient as is*, *sufficient if the following is added* (list the minimum additions), or *insufficient* (say why).
3. **Positioning**: which claims in the paper are safe, which are at risk of being contradicted by prior work, and which sentences overstate novelty. Quote the sentence.
4. **Missing related work**: important papers the authors should cite, with DOI.
5. **If the planned items were completed** (energy measurement, integration study with stream-coupled custom instructions on a RISC-V core, a second neuron model, an application benchmark): which ones would change the verdict, and in what order of value for effort.

Be direct and critical; do not flatter. State your uncertainty and the limits of your search. Output as numbered sections matching the tasks.

IMPORTANT for automatic processing: the very last two lines of your answer must be exactly
`OVERALL VERDICT: <one of: sufficient as is | sufficient if | insufficient>` and
`MINIMUM ADDITIONS: <semicolon-separated list, or none>`.
