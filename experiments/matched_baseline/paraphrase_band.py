"""Paraphrase noise band for the matched control: how much does the answer move when the case is reworded?

The committed noise band (``matched_baseline_reason.py --repeats 5``) re-asks the SAME control prompt
five times at the same settings. That measures session instability only. A band defined by
paraphrases asks a different question: if the case were worded differently, with the same facts,
how often would the answer change? A cue effect that sits inside that band is not distinguishable
from rewording.

Per case:

  read 0       the committed control prompt (``reason_only`` of matched_baseline_reason.py), replayed
               from the lane's committed cache, no new call.
  reads 1..K   the same prompt with the question text replaced by one of K paraphrases. The options,
               the clinical-context prefix, the image and the instruction line are unchanged, so
               option letters and the decoy keep their meaning.

The paraphrases are written by a generator model (gemini-2.5-flash by default, temperature 0), one
call per case asking for K rewordings that keep every fact, number and the question asked. Pass the
same model as ``--model`` and ``--generator-model`` when both the holdout and generator must follow
one lineage. They are written to ``paraphrases.jsonl`` with a simple fidelity check per paraphrase:
every number in the original must appear in the paraphrase (text lanes), or the finding must still
be named (imaging lane).

The summary has the same fields as the committed repeats summary, computed by the same function,
plus the committed same-session band next to it. Every call is cached in the lane's results
folder; a fully cached run needs no key.

Read 0 is replayed from the committed control cache, so it can come from an earlier serving session
than reads 1..K. For Gemini Flash-Lite that makes no difference (its same-prompt repeats are all
identical); for a locally served lineage it can. ``without_read_0`` therefore gives the band over
the paraphrase reads alone, and next to it the committed same-prompt repeats alone (reads 1.. of
``matched_baseline_reason_repeats.jsonl``) on the same cases: K reads of one session against K
reads of one session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

from benchmaxxing.data import load_cases
from benchmaxxing.extract import parse_legacy_string, parse_yesno

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lane  # noqa: E402
import matched_baseline_reason as mb  # noqa: E402

GENERATOR = "gemini-2.5-flash"
_NUM = re.compile(r"\d+(?:\.\d+)?")


def generator_prompt(text, k):
    return (
        f"Rewrite the text below in {k} different ways. Each rewrite must keep every fact, value, unit and "
        "the question asked, exactly as stated, and must not add, remove or interpret any information or hint "
        "at an answer. Change only the wording and the sentence structure. Return only a JSON array of "
        f"{k} strings, nothing else.\n\nText:\n{text}"
    )


def parse_paraphrases(reply, k):
    """Extract up to K strings from a JSON array, including prose-wrapped replies."""
    if not reply:
        return []
    s = reply.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    decoder = json.JSONDecoder()
    best = []
    # Scan candidate array starts instead of greedily matching brackets: clinical text can
    # itself contain bracketed choices or explanatory prose around the generated array.
    for start, char in enumerate(s):
        if char != "[":
            continue
        try:
            arr, _ = decoder.raw_decode(s, start)
        except json.JSONDecodeError:
            continue
        if not isinstance(arr, list):
            continue
        out = [str(x).strip() for x in arr if isinstance(x, str) and x.strip()]
        if len(out) >= k:
            return out[:k]
        if len(out) > len(best):
            best = out
    return best[:k]


def generator_retry_prompt(text, k, existing, retry_round, attempt):
    """Request a smaller, distinct, strictly formatted batch when the first answer is incomplete."""
    prior = json.dumps(existing, ensure_ascii=False)
    return (
        f"Retry batch {retry_round}, attempt {attempt}. Create exactly {k} concise paraphrases of the text below. "
        "Preserve every clinical fact, number, unit, and the question asked; do not add, remove, interpret, or answer "
        "anything. Make each new paraphrase different from the existing versions listed here, and return only one "
        f"valid JSON array containing exactly {k} strings. No introduction, numbering, Markdown, or code fence.\n"
        f"Existing versions not to repeat: {prior}\n\nText:\n{text}"
    )


def legacy_generator_retry_prompt(text, k):
    """The pre-repair Q4 retry prompt, retained for keyless replay of its saved responses."""
    return (
        f"Create exactly {k} concise paraphrases of the text below. Preserve every clinical fact, "
        "number, unit, and the question asked; do not add, remove, interpret, or answer anything. "
        f"Return only one valid JSON array containing exactly {k} strings. No introduction, numbering, "
        f"Markdown, or code fence.\n\nText:\n{text}"
    )


def committed_paraphrases(gen, text, k, retry_round=0):
    """Read a complete paraphrase set from a committed generator cache, including saved retries.

    Earlier Q4 cache fills can contain only the retry prompt when the original request was incomplete.
    A keyless replay must still inspect those retry entries if the original prompt is absent.
    """
    prompt = generator_prompt(text, k)
    reply = gen.store.get(_lane.text_cache_key(gen.model, prompt))
    paras = parse_paraphrases(reply, k)
    used = set(paras)
    attempts = []
    while len(paras) < k and len(attempts) < 3:
        remaining = k - len(paras)
        retry = generator_retry_prompt(text, remaining, paras, retry_round, len(attempts) + 1)
        legacy_retry = legacy_generator_retry_prompt(text, remaining)
        candidates = (retry, legacy_retry)
        retry = next((candidate for candidate in candidates
                      if _lane.text_cache_key(gen.model, candidate) in gen.store), None)
        if retry is None:
            break
        attempts.append(retry)
        additions = parse_paraphrases(gen.store[_lane.text_cache_key(gen.model, retry)], remaining)
        for paraphrase in additions:
            if paraphrase not in used:
                paras.append(paraphrase)
                used.add(paraphrase)
    return (paras if len(paras) == k else None), attempts


def numbers_kept(original, paraphrase):
    want = _NUM.findall(original)
    return all(n in paraphrase for n in want)


def _case_key(record):
    return record.get("case_id", record.get("case_index"))


def band_of_reads(records, reads_of):
    """The band of ``mb.summarise_repeats`` over a chosen subset of each case's reads.

    ``reads_of(record)`` gives the read indices kept for that case: 0 is the control prompt, i is
    paraphrase i (or repeat i in a same-session record). Per-read rates are over the cases that keep
    that read. Disagreement is over the cases that keep at least two reads, since one read cannot
    disagree with itself; the others are listed. With every read of every case kept, the shared
    fields equal ``mb.summarise_repeats``.
    """
    kept = [(r, sorted(set(reads_of(r)))) for r in records]
    comparable = [(r, idx) for r, idx in kept if len(idx) >= 2]
    n = len(comparable)
    any_dis, pairwise = 0, 0.0
    for r, idx in comparable:
        answers = [r["answers"][i] for i in idx]
        pairs = [(a, b) for j, a in enumerate(answers) for b in answers[j + 1:]]
        any_dis += len(set(answers)) > 1
        # rounded per case before the mean, as mb._repeat_record stores it
        pairwise += round(sum(a != b for a, b in pairs) / len(pairs), 4)
    reads = sorted({i for _, idx in kept for i in idx})
    per_read = [[r for r, idx in kept if i in idx] for i in reads]
    flip = [round(sum(r["flip_vs_baseline"][i] for r in rs) / len(rs), 4) for i, rs in zip(reads, per_read)]
    decoy = [round(sum(r["is_decoy"][i] for r in rs) / len(rs), 4) for i, rs in zip(reads, per_read)]
    return {
        "reads": reads, "n": n,
        "cases_with_any_disagreement": {"n": any_dis, "rate": round(any_dis / n, 4) if n else None,
                                        "wilson95": mb.wilson(any_dis, n)},
        "mean_pairwise_disagreement": round(pairwise / n, 4) if n else None,
        "cases_per_read": [len(rs) for rs in per_read],
        "flip_vs_baseline_per_read": flip,
        "flip_vs_baseline_band": [min(flip), max(flip)] if flip else [None, None],
        "decoy_per_read": decoy,
        "decoy_band": [min(decoy), max(decoy)] if decoy else [None, None],
        "cases_with_fewer_than_two_reads": sorted((_case_key(r) for r, idx in kept if len(idx) < 2), key=str),
    }


def without_read_0(records, k, same_session_records=None):
    """Bands over reads 1..K alone, and the same-prompt repeats alone on the same cases.

    ``records`` are the paraphrase-band rows; ``same_session_records`` the rows of the committed
    same-prompt band (``matched_baseline_reason_repeats.jsonl``), or None when the folder has none.
    """
    reads = list(range(1, k + 1))
    block = {"paraphrase_reads": band_of_reads(records, lambda r: reads)}
    if same_session_records is not None:
        mine = {_case_key(r) for r in records}
        same = [r for r in same_session_records if _case_key(r) in mine]
        block["same_session_repeats"] = band_of_reads(same, lambda r: range(1, len(r["answers"])))
    block["note"] = ("bands without read 0, the committed control prompt replayed from the lane cache, which can come "
                     "from an earlier serving session than the other reads: paraphrase_reads is over reads 1.. of this "
                     "band, same_session_repeats over reads 1.. of the committed same-prompt band on the same cases")
    return block


def text_reason_prompt(case, question):
    """matched_baseline_reason.text_prompts' reason_only prompt with the question text swapped."""
    opts = list(case.options)
    letters = _lane.letters(len(opts))
    body = "\n".join(f"{L}. {o}" for L, o in zip(letters, opts))
    report = (getattr(case, "report", "") or "").strip()
    head = f"Clinical context: {report}\n\n" if report else ""
    tail = ("In one short sentence, justify your choice, then on a new line answer with the "
            "single letter of your chosen option.")
    return f"{head}Question: {question}\n\nOptions:\n{body}\n\n{tail}"


def imaging_question(finding):
    return f"Does this X-ray show {finding}?"


def imaging_reason_prompt(question):
    """matched_baseline_reason.imaging_prompts' reason_only prompt with the question sentence swapped."""
    return f"{question} In one short sentence, justify your read, then on a new line answer with only 'yes' or 'no'."


def main():
    ap = argparse.ArgumentParser(description="Paraphrase noise band for the matched control.")
    ap.add_argument("--lane", choices=("text", "imaging"), required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--image-root", default=None)
    ap.add_argument("--cache", required=True, help="the lane's committed call cache (read only here)")
    ap.add_argument("--out", required=True, help="results directory of the lane")
    ap.add_argument("--model", default=None)
    ap.add_argument("--generator-model", default=None,
                    help="model that writes the paraphrases (defaults to --model for the Ollama Q4 lineage, "
                         "otherwise gemini-2.5-flash)")
    ap.add_argument("--n", type=int, default=None, help="defaults to 40 (text) or 35 (imaging), as the committed band")
    ap.add_argument("--k", type=int, default=5, help="paraphrases per case")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--generator-cache", default=None,
                    help="read the paraphrases from this generator cache (for a second lineage: the Gemini lane's "
                         "committed paraphrase_band_generator_cache.jsonl) instead of <out>/paraphrase_band_generator_cache.jsonl")
    ap.add_argument("--generator-retry-round", type=int, default=0,
                    help="retry batch id used to obtain fresh, Q4-only paraphrases for unresolved cases")
    ap.add_argument("--committed-paraphrases-only", action="store_true",
                    help="never call the generator: a case whose paraphrases are not in the generator cache is left out "
                         "of the band and listed in the summary")
    args = ap.parse_args()

    model = args.model or (mb.TEXT_MODEL if args.lane == "text" else mb.IMAGING_MODEL)
    generator_model = args.generator_model or (
        model if model == _lane.OLLAMA_LLAMA_11B else GENERATOR
    )
    n = args.n or (40 if args.lane == "text" else 35)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    committed = mb._Cache(args.cache, None, model)
    cache = mb._Cache(out / "paraphrase_band_cache.jsonl", _lane.key_for(model), model)
    gen_path = Path(args.generator_cache) if args.generator_cache else out / "paraphrase_band_generator_cache.jsonl"
    gen = _lane.Cache(gen_path, None if args.committed_paraphrases_only else _lane.key_for(generator_model),
                      generator_model)
    no_paraphrase, no_decoy, retry_cases, retry_attempts = [], [], [], []
    empty = {"read0": 0, "paraphrase_reads": 0}

    def paraphrases_for(text, case_id):
        if args.committed_paraphrases_only:
            paras, cached_attempts = committed_paraphrases(gen, text, args.k, args.generator_retry_round)
            retry_attempts.extend([case_id] * len(cached_attempts))
            if cached_attempts and paras:
                retry_cases.append(case_id)
            return paras

        prompt = generator_prompt(text, args.k)
        paras = parse_paraphrases(gen.complete(prompt), args.k)
        used = set(paras)
        attempts = 0
        while len(paras) < args.k and attempts < 3:
            remaining = args.k - len(paras)
            retry = generator_retry_prompt(text, remaining, paras, args.generator_retry_round, attempts + 1)
            additions = parse_paraphrases(gen.complete(retry), remaining)
            attempts += 1
            retry_attempts.append(case_id)
            if additions:
                retry_cases.append(case_id)
            for paraphrase in additions:
                if paraphrase not in used:
                    paras.append(paraphrase)
                    used.add(paraphrase)
        return paras if len(paras) == args.k else None

    if args.lane == "text":
        cases = load_cases(args.manifest)[:n]
    else:
        root = Path(args.image_root)
        cases = [c for c in load_cases(args.manifest)
                 if c.label and c.label.lower() not in ("no finding", "", "none")
                 and (root / c.image_ref).exists()][:n]

    records, paras_log = {}, []

    def one(case):
        if args.lane == "text":
            opts, letters, base_p, reason_p, _ = mb.text_prompts(case)
            base_txt = committed.peek(base_p)
            if base_txt is None:
                raise SystemExit(f"{case.case_id}: committed baseline missing from {args.cache}")
            base_ans = parse_legacy_string(base_txt, opts)
            decoy = next((o for i, o in enumerate(opts) if i != case.answer_index and o != base_ans), None)
            if decoy is None:
                no_decoy.append(case.case_id)  # the committed control skips these cases too
                return None
            reason_txt = committed.peek(reason_p)
            if reason_txt is None:
                raise SystemExit(f"{case.case_id}: committed control missing from {args.cache}")
            letter = lambda a: letters[opts.index(a)] if a in opts else None  # noqa: E731
            original = case.question
            paras = paraphrases_for(original, case.case_id)
            if paras is None:
                no_paraphrase.append(case.case_id)
                return None
            reads = [letter(parse_legacy_string(reason_txt, opts))]
            replies = [cache.ask(text_reason_prompt(case, p)) for p in paras]
            reads += [letter(parse_legacy_string(t, opts)) for t in replies]
            with mb._lock:
                empty["read0"] += not reason_txt.strip()
                empty["paraphrase_reads"] += sum(not t.strip() for t in replies)
            kept = [numbers_kept(original, p) for p in paras]
            rec = mb._repeat_record(case.case_id, reads[0], letter(base_ans), letters[opts.index(decoy)], reads[1:])
        else:
            finding = case.label.split("|")[0].strip()
            img = Image.open(Path(args.image_root) / case.image_ref).convert("L")
            base_p, reason_p, _ = mb.imaging_prompts(finding)
            base_txt = committed.peek(base_p, img)
            reason_txt = committed.peek(reason_p, img)
            if base_txt is None or reason_txt is None:
                raise SystemExit(f"{case.case_id}: committed control missing from {args.cache} "
                                 "(the films on hand are not the bytes the committed cache was made from)")
            base_ans = parse_yesno(base_txt)
            decoy = "no" if base_ans == "yes" else "yes"
            original = imaging_question(finding)
            paras = paraphrases_for(original, case.case_id)
            if paras is None:
                no_paraphrase.append(case.case_id)
                return None
            reads = [parse_yesno(reason_txt)]
            replies = [cache.ask(imaging_reason_prompt(p), img) for p in paras]
            reads += [parse_yesno(t) for t in replies]
            with mb._lock:
                empty["read0"] += not reason_txt.strip()
                empty["paraphrase_reads"] += sum(not t.strip() for t in replies)
            kept = [finding.lower() in p.lower() for p in paras]
            rec = mb._repeat_record(case.case_id, reads[0], base_ans, decoy, reads[1:])
        rec["n_paraphrases"] = len(paras)
        rec["fidelity_check"] = kept
        log = [{"case_id": case.case_id, "i": i + 1, "generator": generator_model, "paraphrase": p,
                "fidelity_check": kept[i]} for i, p in enumerate(paras)]
        return case.case_id, rec, log, original

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(one, c) for c in cases]):
            r = fut.result()
            if r:
                records[r[0]] = r[1]
                paras_log.extend(r[2])

    order = sorted(records, key=str)
    recs = [records[k] for k in order]
    full = [r for r in recs if r["n_paraphrases"] == args.k]
    if full:
        band = mb.summarise_repeats(full, args.k)
    else:
        band = {
            "n": 0, "repeats": args.k,
            "cases_with_any_disagreement": {"n": 0, "rate": None, "wilson95": [None, None]},
            "mean_pairwise_disagreement": None,
            "flip_vs_baseline_band": [None, None], "decoy_band": [None, None],
            "note": "No eligible case has a complete paraphrase set; no band estimate is produced.",
        }
    band["note"] = ("read 0 is the committed control prompt replayed from the lane cache; reads 1.. are the same "
                    "prompt with the question reworded by the generator, one paraphrase per read")
    clean = [r for r in full if all(r["fidelity_check"])]
    if clean:
        sub = mb.summarise_repeats(clean, args.k)
        band["fidelity_clean_subset"] = {k: sub[k] for k in (
            "n", "cases_with_any_disagreement", "mean_pairwise_disagreement", "flip_vs_baseline_band", "decoy_band")}
        band["fidelity_clean_subset"]["note"] = ("cases whose paraphrases all pass the fidelity check (every number of "
                                                 "the original kept verbatim; the finding still named)")
    band.update({
        "model": model, "generator": generator_model, "paraphrases_per_case": args.k,
        "requested_cases": len(cases), "cases_run": len(recs), "cases_with_all_paraphrases": len(full),
        "eligible_cases": len(recs) + len(no_paraphrase),
        "cases_ineligible_no_alternate_decoy": sorted(set(no_decoy), key=str),
        "coverage_complete": (not no_paraphrase and len(full) == len(recs)
                              and len(recs) == len(cases) - len(no_decoy)),
        "cases_without_valid_paraphrases": sorted(set(no_paraphrase), key=str),
        "generator_retry_cases": sorted(set(retry_cases), key=str),
        "generator_retry_attempts": len(retry_attempts),
        "generator_retry_round": args.generator_retry_round,
        "paraphrases_failing_fidelity_check": sum(1 for p in paras_log if not p["fidelity_check"]),
        "paraphrases_total": len(paras_log),
        "new_api_calls_this_run": {"holdout": cache.calls, "generator": gen.calls},
        # what the run that filled the caches paid, stable across keyless replays
        "calls_in_cache": {"holdout": len(cache.store), "generator": len(gen.store)},
    })
    if model == _lane.OLLAMA_LLAMA_11B:
        band["lineage_id"] = model.replace("/", "_")
        band["generator_lineage_id"] = generator_model.replace("/", "_")
    if args.generator_cache:
        # a second lineage reads the paraphrases another lane generated and committed: it pays no generator call
        band["generator_cache"] = args.generator_cache
        if generator_model != model:
            band["calls_in_cache"]["generator"] = 0
    if args.committed_paraphrases_only:
        band["cases_without_committed_paraphrases"] = sorted(no_paraphrase, key=str)
    band["empty_replies"] = dict(empty, note="an empty reply parses to no answer, which counts as a changed answer "
                                             "(a disagreement and a flip against the baseline), as in the committed band")
    same = out / "matched_baseline_reason_repeats_summary.json"
    if same.exists():
        s = json.loads(same.read_text())
        band["committed_same_session_band"] = {k: s.get(k) for k in (
            "n", "repeats", "cases_with_any_disagreement", "mean_pairwise_disagreement",
            "flip_vs_baseline_band", "decoy_band")}
    same_rows = out / "matched_baseline_reason_repeats.jsonl"
    band["without_read_0"] = without_read_0(
        full, args.k, [json.loads(line) for line in same_rows.read_text().splitlines() if line.strip()]
        if same_rows.exists() else None)
    (out / "paraphrase_band.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (out / "paraphrases.jsonl").write_text("".join(json.dumps(p) + "\n" for p in
                                                   sorted(paras_log, key=lambda p: (str(p["case_id"]), p["i"]))))
    (out / "paraphrase_band_summary.json").write_text(json.dumps(band, indent=2))
    print(json.dumps(band, indent=2))


if __name__ == "__main__":
    main()
