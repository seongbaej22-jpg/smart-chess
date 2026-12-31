"""점수를 터미널, 마크다운, JSON으로 내보낸다."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from evals.answer import Answer
from evals.faults import KINDS, Fault
from evals.golden import Case
from evals.judge import Verdict, worksheet
from evals.scoring import AREAS, LAYERS, PARTS, Check, Scores

AREA_POINTS = {a: sum(p.points for p in PARTS.values() if p.area == a) for a in AREAS}
AUTO_POINTS = sum(v for a, v in AREA_POINTS.items() if a != 5)


def headline(scores: Scores, judged: bool) -> str:
    if judged:
        return f"총점 {scores.automatic + scores.areas[5]:.1f} / 100"
    return f"자동 채점 {scores.automatic:.1f} / {AUTO_POINTS:g} (설명력 15점은 아직 채점하지 않음)"


def terminal(scores: Scores, judged: bool, diff: Mapping[str, Any] | None = None) -> str:
    lines = [headline(scores, judged), "", "  치명 결함"]
    lines += [f"    {title}: {len(found)}건  {_places(found)}" for title, found in _by_kind(scores)]
    lines.append("")
    for area, title in AREAS.items():
        if area == 5 and not judged:
            shown = "미채점"
        else:
            shown = f"{scores.areas[area]:5.1f}"
        change = ""
        if diff is not None and str(area) in diff["areas"]:
            change = f"  (이전 {diff['before'][str(area)]:.1f}, {diff['areas'][str(area)]:+.1f}점)"
        lines.append(f"  {area}. {shown} / {AREA_POINTS[area]:<4g} {title}{change}")
    lines.append("")
    shown_layers = []
    for n, rate in scores.layers.items():
        old = "" if diff is None or f"L{n}" not in diff["layers"] else f"{diff['layers'][f'L{n}'][0]:.0%} → "
        shown_layers.append(f"L{n} {old}{rate:.0%}")
    lines.append("  D군 레이어별 통과율  " + "  ".join(shown_layers))
    if scores.unverified:
        lines.append(f"  채점기가 확인하지 못한 것  {_skipped(scores)}")
    if diff is not None:
        lines += ["", f"  이전 대비 {diff['total']:+.1f}점", f"  새로 맞힘: {_ids(diff['gained'])}", f"  새로 틀림: {_ids(diff['broken'])}"]
        lines += [f"  주의: {text}" for text in _cautions(diff)]
    return "\n".join(lines)


def to_json(
    meta: Mapping[str, Any],
    scores: Scores,
    judged: bool,
    checks: Sequence[Check],
    answers: Mapping[str, Sequence[Answer]],
    verdicts: Sequence[Verdict],
) -> dict[str, Any]:
    return {
        "meta": dict(meta),
        "judged": judged,
        "total": round(scores.automatic + (scores.areas[5] if judged else 0), 2),
        "possible": 100 if judged else AUTO_POINTS,
        "areas": {str(a): round(v, 4) for a, v in scores.areas.items() if a != 5 or judged},
        "parts": {n: round(v, 2) for n, v in scores.parts.items() if n != "explain" or judged},
        "faults": {
            kind: [
                {"case": f.case_id, "turn": f.turn, "detail": f.detail}
                for f in scores.faults
                if f.kind == kind
            ]
            for kind in KINDS
        },
        "layer_pass_rate": {f"L{n}": round(v, 3) for n, v in scores.layers.items()},
        "cases": {
            i: {"solved": scores.solved[i], "lost": round(scores.lost[i], 3)} for i in scores.lost
        },
        "failed_checks": [
            {"case": c.case_id, "turn": c.turn, "part": c.part, "name": c.name, "detail": c.detail}
            for c in checks
            if not c.ok
        ],
        "unverified": dict(scores.unverified),
        "verdicts": [{"case": v.case_id, "scores": v.scores, "comment": v.comment} for v in verdicts],
        "answers": {i: [a.dump() for a in given] for i, given in answers.items()},
    }


def compare(new: Mapping[str, Any], old: Mapping[str, Any]) -> dict[str, Any]:
    """이전 성적표와의 차이. 두 쪽 모두 채점한 영역만 견준다."""
    shared = [a for a in new["areas"] if a in old["areas"]]
    areas = {a: round(new["areas"][a] - old["areas"][a], 2) for a in shared}
    both = [i for i in new["cases"] if i in old["cases"]]
    return {
        "against": old["meta"].get("name", ""),
        "same_exam": new["meta"]["golden_sha"] == old["meta"].get("golden_sha"),
        "same_rubric": new["meta"]["rubric"] == old["meta"].get("rubric", 1),
        "commits": [old["meta"].get("commit", ""), new["meta"]["commit"]],
        "before": {a: old["areas"][a] for a in shared},
        "areas": areas,
        "layers": {
            n: [old["layer_pass_rate"][n], new["layer_pass_rate"][n]]
            for n in new["layer_pass_rate"]
            if n in old.get("layer_pass_rate", {})
        },
        "faults": {k: len(v) for k, v in old["faults"].items()} if "faults" in old else None,
        "total": round(sum(areas.values()), 2),
        "gained": [i for i in both if new["cases"][i]["solved"] and not old["cases"][i]["solved"]],
        "broken": [i for i in both if old["cases"][i]["solved"] and not new["cases"][i]["solved"]],
    }


def worst(scores: Scores, count: int = 10) -> list[str]:
    ranked = sorted(scores.lost, key=lambda i: (-scores.lost[i], i))
    return [i for i in ranked if scores.lost[i] > 1e-9][:count]


def worst_lines(scores: Scores, cases: Sequence[Case], checks: Sequence[Check]) -> str:
    """터미널용 오답 목록. 문항마다 가장 크게 잃은 까닭 세 개까지 적는다."""
    title = {case.id: case.title for case in cases}
    lines = []
    for rank, case_id in enumerate(worst(scores), 1):
        failed = [c for c in checks if c.case_id == case_id and not c.ok]
        failed.sort(key=lambda c: scores.unit[c.part] * (c.earned - c.possible))
        lines.append(f"  {rank:2}. {case_id} {title[case_id]} (-{scores.lost[case_id]:.2f}점)")
        lines += [f"        {text}" for text in _reasons(failed)[:3]]
    return "\n".join(lines) or "  없음"


def markdown(
    data: Mapping[str, Any],
    scores: Scores,
    judged: bool,
    cases: Sequence[Case],
    checks: Sequence[Check],
    answers: Mapping[str, Sequence[Answer]],
    verdicts: Sequence[Verdict],
    diff: Mapping[str, Any] | None,
) -> str:
    meta = data["meta"]
    by_id = {case.id: case for case in cases}
    out = [
        f"# 체스 코치 성적표: {meta['name']}",
        "",
        f"**{headline(scores, judged)}**",
        "",
        "| 치명 결함 | 건수 |" + (" 이전 |" if diff and diff["faults"] else "") + " 문항(턴) |",
        "|---|---:|" + ("---:|" if diff and diff["faults"] else "") + "---|",
        *_fault_rows(scores, diff),
        "",
        f"- 채점 대상: `{meta['commit']}`, LLM {meta['llm']}",
        f"- 기준 엔진: {meta['engine']} 깊이 {meta['depth']}, 정답지 `{meta['golden_sha']}`",
        f"- 문항: {len(cases)}개 중 {sum(scores.solved.values())}개 맞힘 (얻을 수 있는 몫의 80% 이상이면 맞힌 것으로 셈)",
        "",
        "## 영역별 성적",
        "",
        "| 영역 | 점수 | 배점 |",
        "|---|---:|---:|",
    ]
    for area, title in AREAS.items():
        got = "미채점" if area == 5 and not judged else f"{scores.areas[area]:.1f}"
        out.append(f"| {area}. {title} | {got} | {AREA_POINTS[area]:g} |")
    out += ["", "| 세부 항목 | 점수 | 배점 | 틀린 검사 |", "|---|---:|---:|---:|"]
    for name, part in PARTS.items():
        if name == "explain":
            continue
        mine = [c for c in checks if c.part == name]
        failed = sum(not c.ok for c in mine)
        out.append(f"| {part.title} | {scores.parts[name]:.1f} | {part.points:g} | {failed} / {len(mine)} |")
    out += ["", "| D군 레이어 | 통과율 | 점수 | 배점 |", "|---|---:|---:|---:|"]
    for n, part_name in LAYERS.items():
        got_points, points = scores.parts[part_name], PARTS[part_name].points
        out.append(f"| Layer {n} | {scores.layers[n]:.0%} | {got_points:.1f} | {points:g} |")
    out.append("")
    out += ["| 문항군 | 맞힘 |", "|---|---:|"]
    for group in ("A", "B-1", "B-2", "B-3", "B-4", "C", "D", "E-1", "E-2"):
        ids = [c.id for c in cases if (c.subgroup or c.group) == group]
        if ids:
            out.append(f"| {group} | {sum(scores.solved[i] for i in ids)} / {len(ids)} |")
    if scores.unverified:
        out += [
            "",
            "**채점기가 확인하지 못한 것**: 아래 수치와 개념은 채점기가 다시 셀 줄 몰라 맞았는지 틀렸는지 모릅니다. "
            "점수를 깎지도 주지도 않았습니다.",
            "",
            f"{_skipped(scores)}",
        ]
    if diff:
        out += [
            "",
            f"## Before / After: `{diff['against']}` 대비 {diff['total']:+.1f}점",
            "",
            f"이전 채점 대상 `{diff['commits'][0]}`, 이번 채점 대상 `{diff['commits'][1]}`",
            "",
            "| 항목 | 이전 | 이번 | 변화 |",
            "|---|---:|---:|---:|",
            *_change_rows(scores, diff),
            "",
            f"- 새로 맞힌 문항: {_ids(diff['gained'])}",
            f"- 새로 틀린 문항: {_ids(diff['broken'])}",
        ]
        out += [f"- 주의: {text}" for text in _cautions(diff)]
    out += ["", "## 최악의 오답 TOP 10", ""]
    for rank, case_id in enumerate(worst(scores), 1):
        out += _mistake(rank, by_id[case_id], scores, checks, answers[case_id])
    if judged:
        out += ["## 설명력 심판의 채점", ""]
        out += [f"- {v.case_id}: {' / '.join(map(str, v.scores))} {v.comment}" for v in verdicts]
    else:
        out += [
            "## 설명력 15점 검수 워크시트",
            "",
            "열 문항을 기준마다 0~5점으로 매깁니다. **합계(150점 만점) ÷ 10**이 설명력 점수입니다.",
            "이 부분을 그대로 다른 LLM에 붙여 넣어 채점을 맡겨도 됩니다.",
            "",
        ]
        out += [worksheet(case, answers[case.id]) for case in cases if case.group == "D"]
    return "\n".join(out).rstrip() + "\n"


def _mistake(
    rank: int, case: Case, scores: Scores, checks: Sequence[Check], answers: Sequence[Answer]
) -> list[str]:
    failed = [c for c in checks if c.case_id == case.id and not c.ok]
    turns = sorted({c.turn for c in failed})
    out = [
        f"### {rank}. {case.id} {case.title} (-{scores.lost[case.id]:.2f}점)",
        "",
        f"- 국면: `{case.fen}`",
        f"- 정답: {case.favored or '비슷함'} / {case.severity} / {', '.join(case.priority)}. {case.rationale}",
        f"- 코치: {answers[0].favored or '비슷함'} / {answers[0].severity} / {', '.join(answers[0].concepts[:3]) or '근거 없음'}",
    ]
    out += [f"- 턴 {t} “{answers[t].question}” → “{answers[t].text}”" for t in turns]
    out += [f"- 틀린 점: {text}" for text in _reasons(failed)]
    return [*out, ""]


def _reasons(failed: Sequence[Check]) -> list[str]:
    """틀린 까닭. 한 잘못이 여러 검사에 걸려도 한 번만 적는다."""
    return list(dict.fromkeys(text for c in failed for text in (c.detail or c.name).split(" / ")))


def _by_kind(scores: Scores) -> list[tuple[str, list[Fault]]]:
    return [(title, [f for f in scores.faults if f.kind == kind]) for kind, title in KINDS.items()]


def _places(faults: Sequence[Fault]) -> str:
    return ", ".join(f"{f.case_id}({f.turn})" for f in faults) or "없음"


def _fault_rows(scores: Scores, diff: Mapping[str, Any] | None) -> list[str]:
    old = (diff or {}).get("faults")
    rows = []
    for kind, (title, found) in zip(KINDS, _by_kind(scores), strict=True):
        before = f" {old.get(kind, 0)} |" if old else ""
        rows.append(f"| {title} | **{len(found)}** |{before} {_places(found)} |")
    return rows


def _change_rows(scores: Scores, diff: Mapping[str, Any]) -> list[str]:
    rows = []
    for area, change in diff["areas"].items():
        now = scores.areas[int(area)]
        rows.append(f"| {area}. {AREAS[int(area)]} | {now - change:.1f} | {now:.1f} | {change:+.1f} |")
    total = sum(scores.areas[int(a)] for a in diff["areas"])
    rows.append(f"| **합계** | **{total - diff['total']:.1f}** | **{total:.1f}** | **{diff['total']:+.1f}** |")
    for name, (old, new) in diff["layers"].items():
        rows.append(f"| {name} 통과율 | {old:.0%} | {new:.0%} | {100 * (new - old):+.0f}%p |")
    return rows


def _cautions(diff: Mapping[str, Any]) -> list[str]:
    found = []
    if not diff["same_rubric"]:
        found.append("채점 기준이 다릅니다. 점수 차이는 코치가 아니라 채점기가 바뀐 결과일 수 있습니다.")
    if not diff["same_exam"]:
        found.append("정답지가 다릅니다. 두 시험에 모두 있는 문항만 맞고 틀림을 견주었습니다.")
    if diff["commits"][0] != diff["commits"][1]:
        found.append("채점한 코치의 버전이 다릅니다.")
    return found


def _skipped(scores: Scores) -> str:
    return ", ".join(f"{name} {count}번" for name, count in scores.unverified)


def _ids(ids: Sequence[str]) -> str:
    return ", ".join(ids) or "없음"
