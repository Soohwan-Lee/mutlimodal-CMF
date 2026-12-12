"""로컬 CMF 카탈로그에서 감성어를 검색하고 후보를 비교합니다."""

import argparse
from collections.abc import Mapping, Sequence
import csv
from decimal import InvalidOperation
from pathlib import Path
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from cmf import workbook
from cmf.gallery import Card, Section, write_gallery
from cmf.generation import RetrievalIndex, contrast_facets, group_shortlist
from cmf.ingest import load_catalog


DEFAULT_CATALOG = Path.home() / "Desktop" / "CMF-private" / "raw" / "2025"


def _positive(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("1 이상의 정수를 입력하세요.")
    return count


def _prompt(label: str) -> str:
    try:
        return input(label).strip()
    except EOFError:
        return ""


def _indices(value: str, available: int) -> list[int]:
    try:
        numbers = [int(number) for number in value.split()]
    except ValueError as error:
        raise ValueError("번호를 공백으로 구분해 입력하세요.") from error
    if any(number < 1 or number > available for number in numbers):
        raise ValueError(f"1부터 {available} 사이의 번호를 입력하세요.")
    return [number - 1 for number in dict.fromkeys(numbers)]


def _choose(label: str, available: int, required: int | None = None) -> list[int]:
    while True:
        try:
            indices = _indices(_prompt(label), available)
            if required is not None and indices and len(indices) != required:
                raise ValueError(f"서로 다른 번호 {required}개를 입력하세요.")
            return indices
        except ValueError as error:
            print(error)


def _save_gallery(
    args: argparse.Namespace,
    catalog: Mapping[str, str],
    title: str,
    details: list[tuple[str, str]],
    sections: Sequence[Section],
) -> None:
    if args.html is None:
        return
    specimen_ids = {card.specimen_id for section in sections for card in section.cards}
    images = {}
    if args.workbook is not None:
        images = workbook.load_images(args.workbook.expanduser(), catalog, specimen_ids)
        details.append(("워크북과 감성어가 일치한 이미지", f"{len(images)} / {len(specimen_ids)}"))
    path = write_gallery(args.html, title, details, sections, images)
    print(f"비교표 저장  {path}")


def _search(
    index: RetrievalIndex, catalog: Mapping[str, str], args: argparse.Namespace
) -> None:
    interactive = args.interactive or args.query is None
    query = (args.query if args.query is not None else _prompt("감성어를 입력하세요. ")).strip()
    if not query:
        raise ValueError("검색어를 입력하세요.")

    print(f"검색어  {query}")
    expansion = index.expand(query)
    for number, term in enumerate(expansion.terms, 1):
        evidence = ", ".join(expansion.term_evidence[term])
        print(f"  {number}. {term}  [감성어 출처 {evidence}]")
    if not expansion.terms:
        print("카탈로그에서 찾은 추가 제안어가 없습니다.")

    accepted = list(dict.fromkeys(args.accept))
    if any(term not in expansion.terms for term in accepted):
        raise ValueError("--accept에는 현재 제안 목록에 있는 감성어를 입력하세요.")
    if interactive and not accepted and expansion.terms:
        indices = _choose(
            "적용할 제안어 번호를 공백으로 구분하세요. Enter로 건너뜁니다. ",
            len(expansion.terms),
        )
        accepted = [expansion.terms[i] for i in indices]
    print(f"적용한 제안어  {', '.join(accepted) if accepted else '없음'}")

    executed_query = " ".join((query, *accepted))
    ranked = [entry for entry in index.rank(executed_query) if entry[1] > 0.0][:args.top]
    if not ranked:
        print("검색어와 일치하는 감성어를 가진 시편이 없습니다.")
    for number, (specimen_id, score) in enumerate(ranked, 1):
        print(f"  {number}. {specimen_id}  {score:.4f}")

    details = [("검색어", query), ("적용한 제안어", ", ".join(accepted) or "없음")]
    for term in expansion.terms:
        status = "적용" if term in accepted else "미적용"
        details.append((f"제안어 {term}", f"{status} · 출처 {', '.join(expansion.term_evidence[term])}"))
    pair = args.compare
    if pair is None and interactive and len(ranked) >= 2:
        indices = _choose(
            "비교할 두 후보 번호를 공백으로 구분하세요. Enter로 건너뜁니다. ",
            len(ranked),
            required=2,
        )
        pair = [ranked[i][0] for i in indices]
    if pair:
        displayed = dict(ranked)
        if len(pair) != 2 or pair[0] == pair[1] or any(key not in displayed for key in pair):
            raise ValueError("검색 결과에서 서로 다른 두 후보를 선택하세요.")
        first_id, second_id = pair
        facets = {key: {"카테고리": key.partition(":")[0]} for key in pair}
        differences = contrast_facets(facets, first_id, second_id)
        print(
            f"시편 비교  {first_id} ({displayed[first_id]:.4f})"
            f" / {second_id} ({displayed[second_id]:.4f})"
        )
        for facet, (first, second) in differences.items():
            print(f"  {facet}  {first} / {second}")
            details.append((facet, f"{first} / {second}"))
        if not differences:
            print(f"  같은 카테고리  {facets[first_id]['카테고리']}")
        ranked = [(specimen_id, displayed[specimen_id]) for specimen_id in pair]

    cards = [
        Card(specimen_id, f"검색 점수 {score:.4f}", (f"카테고리 {specimen_id.partition(':')[0]}",))
        for specimen_id, score in ranked
    ]
    _save_gallery(
        args, catalog, "CMF 개인 시편 비교", details,
        [Section("선택한 시편" if pair else "검색 후보", cards)],
    )


def _members(entries: Sequence[str]) -> dict[str, str]:
    members = {}
    for entry in entries:
        name, separator, query = entry.partition("=")
        name, query = name.strip(), query.strip()
        if not separator or not name or not query:
            raise ValueError("--member에 이름=검색어를 입력하세요.")
        if name in members:
            raise ValueError("구성원 이름은 서로 달라야 합니다.")
        members[name] = query
    if len(members) < 2:
        raise ValueError("구성원 2명 이상의 검색어를 입력하세요.")
    return members


def _group(
    index: RetrievalIndex, catalog: Mapping[str, str], args: argparse.Namespace
) -> None:
    entries = list(args.member)
    if args.interactive or not entries:
        while True:
            query = _prompt(f"구성원 {len(entries) + 1}의 감성어를 입력하세요. Enter로 마칩니다. ")
            if not query:
                break
            entries.append(f"구성원 {len(entries) + 1}={query}")
    members = _members(entries)

    rankings = {
        member: [entry for entry in index.rank(query) if entry[1] > 0.0]
        for member, query in members.items()
    }
    for member, query in members.items():
        print(f"{member}  {query}")
        if not rankings[member]:
            print("  일치하는 후보가 없습니다.")

    sections = []
    print("구성원별 최고 검색 점수를 1로 맞춰 비교합니다.")
    for label, preserve_options in (("평균 점수", False), ("낮은 구성원 점수 우선", True)):
        print(label)
        shortlist = group_shortlist(rankings, args.top, minority_aware=preserve_options)
        if not shortlist:
            print("  후보가 없습니다.")
        cards = []
        for pick in shortlist:
            scores = ", ".join(f"{member} {score:.2f}" for member, score in pick.member_scores.items())
            print(f"  {pick.specimen_id}  평균 {pick.mean_score:.2f}  [{scores}]")
            highlight = ""
            if pick.representative_for:
                highlight = f"목록 내 최고 점수  {', '.join(pick.representative_for)}"
                print(f"    {highlight}")
            cards.append(Card(pick.specimen_id, f"평균 {pick.mean_score:.2f}", (scores,), highlight))
        best = {
            member: max((pick.member_scores[member] for pick in shortlist), default=0.0)
            for member in members
        }
        coverage = ", ".join(f"{member} {score:.2f}" for member, score in best.items())
        sections.append(Section(label, cards, f"목록 내 구성원별 최고 점수  {coverage}"))
    _save_gallery(args, catalog, "CMF 그룹 시편 비교", list(members.items()), sections)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG, help="로컬 카탈로그 폴더")
    commands = parser.add_subparsers(dest="command", required=True)
    individual = commands.add_parser("individual", help="개인 검색과 시편 비교")
    individual.add_argument("query", nargs="?")
    individual.add_argument("--accept", action="append", default=[], metavar="제안어")
    individual.add_argument("--compare", nargs=2, metavar=("시편1", "시편2"))
    group = commands.add_parser("group", help="구성원별 추천 후보 비교")
    group.add_argument("--member", action="append", default=[], metavar="이름=검색어")
    for command in (individual, group):
        command.add_argument("--top", type=_positive, default=5)
        command.add_argument("--interactive", action="store_true")
        command.add_argument("--html", type=Path, help="저장소 밖에 만들 오프라인 HTML 파일")
        command.add_argument("--workbook", type=Path, help="시편 이미지 확인에 사용할 로컬 XLSX")
    args = parser.parse_args(argv)
    if args.workbook is not None and args.html is None:
        parser.error("--workbook을 지정하려면 --html도 지정하세요.")

    try:
        catalog = load_catalog(args.catalog.expanduser())
        index = RetrievalIndex(catalog)
        if args.command == "individual":
            _search(index, catalog, args)
        else:
            _group(index, catalog, args)
    except (BadZipFile, ParseError, KeyError, InvalidOperation) as error:
        parser.exit(1, f"워크북을 읽을 수 없습니다. ({type(error).__name__})\n")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
