"""여러 모델의 반복 실행 기록을 한 표로 묶는다 (reports/20261211_local_slm_first_run.md 의 원본).

    uv run python scripts/summarize_first_run.py \
        --model gpt-4o-mini eval/runs/<수정용>.jsonl eval/runs/<채점용>.jsonl \
        --model qwen3.5:2b  eval/runs/<수정용>.jsonl eval/runs/<채점용>.jsonl \
        --json reports/data/20261211_local_slm_first_run.json

--model 마다 이름, 수정용 기록, 채점용 기록 순서로 준다. 채점은 eval/score.py 의 함수를 그대로 쓴다.

채점용 기록에서는 요약 숫자만 꺼낸다. 문항 id, 발화, 건별 결과는 수정용 기록에서만 꺼낸다
(채점용 문항이 리포트나 커밋에 새지 않게 하려는 것이다).

메모리 사용량은 기록 옆의 .meta.json (ollama.loaded) 에서 읽는다. 같은 이름의 .mem.json 이 있으면
(실행 전후 nvidia-smi 사용량을 적어 둔 파일) GPU 메모리 증가분도 함께 낸다.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.graph import JSON_TYPES, load_tool_specs  # noqa: E402
from eval.score import VERDICTS, score_record, summarize_repeats  # noqa: E402

SPECS = load_tool_specs()
FAILURES = [kind for kind in VERDICTS if kind != "정답"]
SLOW_SECONDS = 5  # 이보다 오래 걸린 턴을 따로 센다
LONG_OUTPUT = 1000  # 출력 토큰이 이보다 많은 턴을 따로 센다 (도구 호출은 보통 수십 토큰)


def load(path: Path) -> tuple[list[dict], dict, dict]:
    """(기록, meta, 메모리 측정값)."""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    memory_path = path.with_suffix(".mem.json")
    memory = json.loads(memory_path.read_text(encoding="utf-8")) if memory_path.exists() else {}
    return records, meta, memory


def why_rejected(tool: str, args: dict | None) -> str:
    """형식 오류로 거절된 호출이 무엇을 어겼는지. agent/graph.py 의 validate 와 같은 순서로 본다."""
    spec = SPECS.get(tool)
    if spec is None:
        return "없는 도구 이름"
    properties = spec["parameters"]["properties"]
    for name, value in (args or {}).items():
        if value is None:
            continue
        if name not in properties:
            return "없는 인자 이름"
        rule = properties[name]
        if "enum" in rule:
            if value not in rule["enum"]:
                return "허용값 밖"
            continue
        kind = rule["type"]
        if kind == "integer" and isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) != (kind == "boolean") or not isinstance(
            value, JSON_TYPES[kind]
        ):
            return "타입 불일치"
        low, high = rule.get("minimum"), rule.get("maximum")
        if low is not None and value < low or high is not None and value > high:
            return "범위 밖"
    return "도구 함수가 거절"


def aggregate(records: list[dict], meta: dict, memory: dict) -> dict:
    """실행 한 번(반복 포함)의 요약 숫자. 문항을 알아볼 수 있는 내용은 넣지 않는다."""
    rows = [score_record(record) for record in records]
    summary = summarize_repeats(records, rows)
    stats = summary["turn_stats"]
    turns = [turn for record in records for turn in record.get("turn_results") or []]
    rejected = Counter(
        why_rejected(turn["selected_tool"], turn.get("selected_args"))
        for turn in turns
        if turn.get("code") in ("unknown_tool", "out_of_range")
    )
    latencies = [value for record in records for value in record["latencies"]]
    local = meta.get("ollama") or {}
    loaded = local.get("loaded") or {}
    before, after = memory.get("gpu_used_before_mb"), memory.get("gpu_used_after_mb")
    success = summary["overall"]["task_success"]
    return {
        "model": meta["model"],
        "quantization": meta.get("quantization"),
        "num_ctx": meta.get("num_ctx"),
        "think": meta.get("think"),
        "commit": meta.get("commit"),
        "started_at": meta.get("started_at"),
        "seconds": meta.get("seconds"),
        "cases": summary["cases"],
        "repeat": len(summary["runs"]),
        "turns": stats["turns"],
        "task_success": {key: success[key] for key in ("mean", "min", "max", "values")},
        "tool_acc": summary["overall"]["tool_acc"]["mean"],
        "arg_acc": summary["overall"]["arg_acc"]["mean"],
        "verdicts": {kind: summary["verdicts"]["전체"][kind] for kind in VERDICTS},
        "format_errors": stats["reasons"]["형식 오류"],
        "format_error_kinds": dict(rejected),
        "selected_turns": stats["selected"],
        "text_turns": stats["text_turns"],
        "text_asked_turns": stats["text_asked"],
        "multi_call_turns": summary["multi_call_turns"],
        "latency_p50": summary["latency_p50"],
        "latency_p95": summary["latency_p95"],
        "latency_max": max(latencies, default=None),
        "slow_turns": sum(value > SLOW_SECONDS for value in latencies),
        "long_output_turns": sum((turn.get("output_tokens") or 0) > LONG_OUTPUT for turn in turns),
        "input_tokens_mean": stats["input_tokens_mean"],
        "input_tokens_max": stats["input_tokens_max"],
        "output_tokens_max": max(
            (turn["output_tokens"] for turn in turns if turn.get("output_tokens") is not None),
            default=None,
        ),
        "model_file_bytes": local.get("size_bytes"),
        "ollama_ps_bytes": loaded.get("size_bytes"),
        "gpu_percent": loaded.get("gpu_percent"),
        "context_length": loaded.get("context_length"),
        "gpu_memory_added_mb": after - before if before is not None and after is not None else None,
        "runner_ram_mb": round(memory["llama_server_rss_kb"] / 1024)
        if memory.get("llama_server_rss_kb")
        else None,
        "by_type": {
            name: {"n": group["n"]} | {k: group["task_success"][k] for k in ("mean", "min", "max")}
            for name, group in summary["by_type"].items()
        },
    }


def _picked(turn: dict) -> str:
    if not turn.get("selected_tool"):
        return f"도구 없음 → {turn['outcome']}"
    args = json.dumps(turn.get("selected_args") or {}, ensure_ascii=False)
    code = f" ({turn['code']})" if turn.get("code") else ""
    return f"{turn['selected_tool']} {args} → {turn['outcome']}{code}"


def _expected(expected: dict) -> str:
    if expected.get("ask"):
        return "되묻기"
    if expected.get("tool") is None:
        chosen = expected.get("selected_tool")
        return f"실행 안 함 (고를 도구 {chosen})" if chosen else "도구 없음"
    return f"{expected['tool']} {json.dumps(expected.get('args', {}), ensure_ascii=False)}"


def dev_details(records: list[dict]) -> dict:
    """수정용 기록에서만 뽑는 건별 내용: 자주 틀린 문항과 문제 유형별 예시."""
    by_case: dict[str, list[tuple[dict, dict]]] = {}
    for record in records:
        by_case.setdefault(record["id"], []).append((record, score_record(record)))
    wrong = []
    for case_id, results in by_case.items():
        misses = [(record, row) for record, row in results if not row["task_ok"]]
        if len(misses) < 2:
            continue
        record, row = misses[0]
        picks = Counter(_picked(r["turn_results"][-1]) for r, _ in misses if r["turn_results"])
        wrong.append(
            {
                "id": case_id,
                "type": row["type"],
                "wrong": len(misses),
                "runs": len(results),
                "verdict": Counter(r["verdict"] for _, r in misses).most_common(1)[0][0],
                "utterance": row["utterance"],
                "expected": _expected(record["expected"]),
                "picked": picks.most_common(1)[0][0] if picks else "-",
            }
        )
    examples: dict[str, list[dict]] = {}
    for record in records:
        for turn in record.get("turn_results") or []:
            kinds = []
            if turn.get("code") in ("unknown_tool", "out_of_range"):
                kinds.append(why_rejected(turn["selected_tool"], turn.get("selected_args")))
            if len(turn.get("tool_calls") or []) > 1:
                kinds.append("도구 호출 2개 이상")
            if not turn.get("selected_tool") and record["type"] != "no_tool":
                kinds.append("도구 없이 글로 답함")
            for kind in kinds:
                examples.setdefault(kind, []).append(
                    {
                        "id": record["id"],
                        "run": record.get("run", 1),
                        "type": record["type"],
                        "utterance": turn["utterance"],
                        "expected": _expected(record["expected"]),
                        "picked": _picked(turn),
                        "calls": len(turn.get("tool_calls") or []),
                        "answer": turn.get("final_answer", "")
                        if not turn.get("selected_tool")
                        else "",
                    }
                )
    return {"wrong_twice_or_more": wrong, "examples": examples}


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _gb(size: int | None) -> str:
    return "-" if size is None else f"{size / 1e9:.1f}GB"


def _num(value, pattern: str = "{:,}") -> str:
    return "-" if value is None else pattern.format(value)


def overview_table(results: dict) -> list[str]:
    lines = [
        "| 모델 | 평가셋 | 건수×회 | 정답률 평균 (최소~최대) | 오작동 | 미수행 | 응답 방식 오류 "
        "| 오류 | 형식 오류(턴) | p50 / p95 (s) | 입력 토큰 평균 / 최대 "
        "| 메모리 (ollama ps / GPU 증가분) | 모델 파일 |",
        "|" + "------|" * 13,
    ]
    for name, sets in results.items():
        for label, key in (("수정용", "dev"), ("채점용", "holdout")):
            a = sets[key]
            rate = a["task_success"]
            verdicts = " | ".join(str(a["verdicts"][kind]) for kind in FAILURES)
            added = _num(a["gpu_memory_added_mb"], "{:,}MiB")
            lines.append(
                f"| {name} | {label} | {a['cases']}×{a['repeat']} "
                f"| {_pct(rate['mean'])} ({_pct(rate['min'])}~{_pct(rate['max'])}) | {verdicts} "
                f"| {a['format_errors']} | {a['latency_p50']:.2f} / {a['latency_p95']:.2f} "
                f"| {_num(round(a['input_tokens_mean']))} / {_num(a['input_tokens_max'])} "
                f"| {_gb(a['ollama_ps_bytes'])} / {added} | {_gb(a['model_file_bytes'])} |"
            )
    return lines


def type_table(results: dict, key: str) -> list[str]:
    names = list(results)
    types = sorted({t for sets in results.values() for t in sets[key]["by_type"]})
    lines = ["| 유형 | 문항 수 | " + " | ".join(names) + " |", "|" + "------|" * (len(names) + 2)]
    for kind in types:
        cells = [_pct(results[name][key]["by_type"].get(kind, {}).get("mean")) for name in names]
        count = next(iter(results.values()))[key]["by_type"][kind]["n"]
        lines.append(f"| {kind} | {count} | " + " | ".join(cells) + " |")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="모델별 반복 실행 기록을 한 표로 묶는다")
    parser.add_argument(
        "--model",
        nargs=3,
        action="append",
        required=True,
        metavar=("이름", "수정용.jsonl", "채점용.jsonl"),
    )
    parser.add_argument("--json", default=None, help="요약을 쓸 json 경로")
    args = parser.parse_args()

    results, details = {}, {}
    for name, dev_path, holdout_path in args.model:
        dev_records, dev_meta, dev_memory = load(Path(dev_path))
        results[name] = {
            "dev": aggregate(dev_records, dev_meta, dev_memory),
            "holdout": aggregate(*load(Path(holdout_path))),
        }
        details[name] = dev_details(dev_records)

    print("## 모델 × 평가셋\n")
    print("\n".join(overview_table(results)))
    for label, key in (("수정용", "dev"), ("채점용", "holdout")):
        print(f"\n## 유형별 정답률: {label} (회차 평균)\n")
        print("\n".join(type_table(results, key)))
    for name, detail in details.items():
        wrong = sorted(detail["wrong_twice_or_more"], key=lambda item: item["id"])
        print(f"\n## 수정용에서 3회 중 2회 이상 틀린 문항: {name} ({len(wrong)})\n")
        print("| id | 유형 | 틀린 횟수 | 판정 | 발화 | 기대 | 모델이 고른 것 |")
        print("|----|------|-----------|------|------|------|----------------|")
        for item in wrong:
            print(
                f"| {item['id']} | {item['type']} | {item['wrong']}/{item['runs']} "
                f"| {item['verdict']} | {item['utterance']} | {item['expected']} "
                f"| {item['picked']} |"
            )
    if args.json:
        payload = {"results": results, "dev_details": details}
        Path(args.json).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
