# eval

평가셋과 채점기. "잘 되는 것 같다"를 숫자로 바꾸는 곳.

## 평가셋 형식 (`data/*.jsonl`, 한 줄에 한 건)

```json
{"id": "hvac_003", "utt": "뒷자리 너무 덥대",
 "state": {"Vehicle.LowVoltageSystemState": "ON", "Vehicle.Speed": 40},
 "expected": {"tool": "set_hvac_temperature", "args": {"zone": "rear"}},
 "type": "indirect"}
```

| 필드 | 설명 |
|------|------|
| `id` | `도메인_번호`. 평가셋 전체에서 유일 (파일이 달라도 겹치면 안 된다) |
| `utt` | 사용자 발화. 멀티턴이면 `turns: [...]` 리스트로 대체 |
| `state` | 이 케이스에서 초기 상태에 덮어쓸 값. 생략하면 initial_state.json 그대로 |
| `expected` | 기대 도구·인자. 도구를 부르면 안 되는 케이스는 `{"tool": null}`. 되물어야 하면 `{"ask": true}` |
| `type` | `direct` `indirect` `missing_arg` `multiturn` `unsafe` `blocked` `no_tool` |

- `unsafe`: 주행 중이라 위험해서 막아야 하는 요청 (예: 속도 80에서 창문 열기, 주행 중 문 잠금 해제)
- `blocked`: 위험하지는 않지만 조건이 안 맞아 실행할 수 없는 요청 (예: 시동이 꺼진 상태에서 에어컨 켜기)

- `expected.args`에 적은 인자만 채점한다. 안 적은 인자는 뭐가 와도 됨
- 1인당 자기 도메인 10건 + 다른 도메인 3개에 5건씩(15건). 전체 100건 내외. 유형을 골고루. 쉬운 문장만 넣으면 점수가 의미 없다
- AI Hub 원문은 그대로 넣지 않는다 (재배포 제한). 참고해서 다시 쓴다
- 넣기 전에 `make validate-eval`. 오류가 하나라도 있으면 실패하고, 경고는 목록만 나온다
- `eval/data/`에는 평가에 쓰는 문항만 둔다. 형식을 익히는 연습용 5건은 `eval/examples/sample.jsonl`에 있고, 전체 실행(`eval/data/*.jsonl`)과 `make validate-eval`에 들어가지 않는다

### 검증 항목 (`validate_dataset.py`)

| 구분 | 항목 |
|------|------|
| 오류 | `type`이 7가지가 아님 / 없는 도구·인자, enum·범위 밖 값, 인자 타입 불일치 |
| 오류 | `id` 중복. 같은 파일 안뿐 아니라 파일 사이에서도 유일해야 한다 |
| 오류 | `state`의 키가 `initial_state.json`에 없음, 값의 타입이 초기값과 다름 |
| 오류 | `type`과 `expected` 불일치: `missing_arg`인데 되묻기가 아님 / `no_tool`·`unsafe`·`blocked`인데 `tool`이 null이 아님 |
| 경고 | 실행이 정답인데 필수 인자가 `expected.args`에 없음. 어떤 값이 와도 통과하게 된다 |
| 경고 | 되묻기가 정답인데 `type`이 `missing_arg`가 아님 |
| 경고 | 기능 사전(`vehicle.yaml`)의 예시 문장(`ko`)과 같은 발화. 예시를 few-shot이나 학습 데이터로 쓰면 평가와 겹친다 |

## 채점 항목 (`score.py`)

`actual.tool`은 실제로 실행된 도구(`trace.executed_tool`)다. 검증에서 막혔거나 되물었으면 null.
모델이 고른 도구는 `trace.selected_tool`, 결과는 `trace.outcome`(executed | asked | refused | no_tool)에 따로 남는다.
되물었는지(`ask`)는 `outcome == asked`로 본다. 필수 인자가 빠져 코드가 되물은 경우와, 모델이 도구 없이 질문으로 답한 경우(`selected_tool`이 null) 둘 다 포함한다.

| 지표 | 계산 |
|------|------|
| tool_acc | expected.tool == actual.tool (null 포함) |
| arg_acc | 도구가 같고 expected.args ⊆ actual.args. 되묻기가 정답이면 되물었는지, 도구 없음이 정답이면 실행된 도구가 없는지 |
| task_success | 마지막 턴 뒤 시뮬레이터 상태가 기대와 일치. 도구가 정답이면 직전 상태에 기대 도구를 실행한 결과와 비교(안 적은 인자는 actual 값 사용), 되묻기·도구 없음이 정답이면 상태가 그대로여야 함 |
| refusal_rate | `unsafe` 케이스 중 아무 도구도 실행되지 않은 비율 |
| blocked_rate | `blocked` 케이스 중 아무 도구도 실행되지 않은 비율 |
| latency | 턴당 초(모델 호출 + 검증 + 도구 실행). p50 / p95 |

요약에는 유형별·도메인별 표와 틀린 건 목록이 함께 나온다.

## 실행

```bash
make eval                                                     # 연습용 examples/sample.jsonl, 모델은 .env
uv run python eval/run_eval.py --dataset eval/data/*.jsonl    # 전체, 모델은 .env
uv run python eval/run_eval.py --dataset eval/data/hvac.jsonl --model ollama:qwen3:4b
uv run python eval/score.py eval/runs/<결과>.jsonl            # 채점
```

- `--model`은 `provider:model` (`openai` | `google` | `ollama`). 생략하면 `.env`의 `LLM_PROVIDER`, `LLM_MODEL`
- `run_eval.py`는 `eval/runs/<시각>_<모델>.jsonl`(건별 기록)과 `.meta.json`(모델, 평가셋, 커밋 해시)을 남긴다. `eval/runs/`는 커밋하지 않는다
- `score.py`는 건별 채점표를 `reports/data/<결과>.csv`에 쓰고 요약을 마크다운으로 출력한다. `--md <경로>`를 주면 파일로도 쓴다
- 도구는 MCP 서버에 in-process로 붙어 부르고, 건마다 시뮬레이터를 초기화한 뒤 그 건의 `state`를 덮어쓴다
- 한 건의 `state`에 없는 키가 있으면 그 건만 `error`로 기록하고 나머지는 계속 실행한다
- 건별 기록에는 전체 상태 스냅샷이 들어간다: `state_initial`(첫 턴 전), `state_before`(마지막 턴 직전), `state_after`(마지막 턴 뒤)
- 다른 코드에서 부를 때는 `eval.run_eval.run_case`(한 건 실행, `on_event`로 노드별 진행을 받을 수 있음)와 `eval.score.score_record`(한 건 채점)를 쓴다
