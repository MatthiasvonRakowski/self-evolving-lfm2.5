"""plot_results.py: the figures are built from final_results.json alone, carry every model, method and
seed mark with a hover title, and name the excluded cells."""
import json

import plot_results as plot


def _results(tmp_path):
    rows, comparisons = [], []
    for seed in (42, 43):
        for model in ("m_a", "m_b"):
            for artifact, score in (("baseline", 0.5), ("aflow", 0.6), ("bilevel", 0.55)):
                rows.append({"seed": seed, "benchmark": "gsm8k", "model": model, "artifact": artifact,
                             "score": score + seed / 1000, "n": 300, "error_rate": 0.0,
                             "trained_on": "gsm8k", "transfer": False})
            for method, diff, p in (("aflow", 0.1, 0.01), ("bilevel", 0.05, 0.4)):
                comparisons.append({"seed": seed, "benchmark": "gsm8k", "model": model, "method": method,
                                    "reference": "baseline", "n_pairs": 300, "diff": diff,
                                    "diff_ci": [diff - 0.05, diff + 0.05], "p_value": p, "p_holm": p})
    payload = {"seeds": [42, 43], "eval_rows": rows, "paired_comparisons": comparisons,
               "invalid_rows": [{"seed": 43, "benchmark": "ifeval", "model": "m_b", "artifact": "aflow",
                                 "reported_score": 0.2, "error_rate": 0.03, "reason": "9/300"}]}
    (tmp_path / "final_results.json").write_text(json.dumps(payload))
    return tmp_path


def test_summary_and_paired_diffs():
    base = _results(__import__("pathlib").Path(__import__("tempfile").mkdtemp()))
    eval_rows, comparisons, invalid, seeds = plot.load(str(base))
    stats, meta = plot.summarise(eval_rows)
    mean, std, n = stats[("gsm8k", "m_a", "aflow")]
    assert n == 2 and abs(mean - 0.6425) < 1e-9 and std > 0
    assert meta["gsm8k"] == (False, "gsm8k")
    diffs = plot.paired_to_baseline(comparisons)
    assert diffs[("gsm8k", "m_a", "aflow")] == [(42, 0.1, 0.01), (43, 0.1, 0.01)]
    assert ("gsm8k", "m_a", "baseline") not in diffs


def test_figures_are_written_with_marks_titles_and_footnote(tmp_path):
    base = _results(tmp_path)
    written = plot.build_figures(str(base), str(tmp_path / "fig"))
    names = {p.split("/")[-1] for p in written}
    assert {"scores.svg", "deltas.svg", "summary.svg"} <= names
    scores = (tmp_path / "fig" / "scores.svg").read_text()
    deltas = (tmp_path / "fig" / "deltas.svg").read_text()
    assert scores.startswith("<svg") and deltas.startswith("<svg")
    assert "m_a" in scores and "m_b" in scores
    assert "<title>m_a · AFlow: 0.643 ± 0.001 (n=2)</title>" in scores
    assert "<title>m_a · AFlow · seed 42: +0.100 (p Holm 0.010)</title>" in deltas
    assert "<title>m_a · Bilevel: mean +0.050 over 2 seeds</title>" in deltas
    # the mean mark of a non-significant seed is hollow (white face, coloured edge)
    assert 'fill="#ffffff" stroke="#00b894"' in deltas
    assert "Excluded (execution-error rate above the threshold): seed 43 IFEval m_b AFlow." in scores
    summary = (tmp_path / "fig" / "summary.svg").read_text()
    assert "<title>m_a · AFlow: +0.100 ± 0.000 (n=2)</title>" in summary


def test_rows_are_grouped_by_architecture():
    models = plot.ordered({"qwen3_1_7b_16k", "lfm2_5_16k", "rwkv7_1_5b_16k"}, plot.MODEL_ORDER)
    assert models == ["lfm2_5_16k", "rwkv7_1_5b_16k", "qwen3_1_7b_16k"]
    tops, spans, height = plot.row_layout(models)
    assert tops == [0, plot.ROW_H, 2 * plot.ROW_H + plot.GROUP_GAP]
    assert spans == [(0, 2 * plot.ROW_H), (2 * plot.ROW_H + plot.GROUP_GAP, height)]
    labels = "\n".join(plot.model_labels(0, models))
    assert ">non-Transformer<" in labels and ">Transformer<" in labels
    assert ">RWKV-7 recurrent<" in labels and ">decoder-only Transformer<" in labels
    # models outside the table: one group, no gap, no header
    tops, spans, _ = plot.row_layout(["m_a", "m_b"])
    assert tops == [0, plot.ROW_H] and len(spans) == 1
    assert "Transformer" not in "\n".join(plot.model_labels(0, ["m_a", "m_b"]))
