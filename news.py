"""뉴스 분석: 최근 뉴스 제목·요약에서 위험 신호와 호재 신호를 찾는다.

뉴스 점수의 주 목적은 '위험 감지'다. 호재는 이미 주가에 반영된 경우가 많아
가점은 작게, 치명적 악재는 감점과 함께 경고 표시를 크게 한다.
지금은 키워드 규칙 기반이며, 나중에 LLM 분류로 바꿀 수 있도록 함수 하나로 분리했다.
"""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable

# 오탐 방지 원칙 (실제 뉴스로 확인한 사례 기반)
# - 회사 이름이 '제목'에 있는 기사만 반영한다. 업종·정책 일반 기사에 이름만 스친 경우를 거른다.
#   · 'SK'가 'SK하이닉스'의 일부로 나온 것처럼, 그 자리에 다른 상장사 이름이 있으면 그 회사 기사로 본다.
#   · 'CJ올리브네트웍스', 'LG생건'처럼 이름 바로 뒤에 글자가 붙으면(조사 제외) 다른 회사(계열사)로 본다.
# - 치명적 키워드는 요약이 아니라 '제목'에 있을 때만 치명적 신호로 본다.
# - 뜻이 여러 개인 단어는 구체적으로 쓴다: '분식'(음식) → '분식회계', '배임죄'(법 개정 논쟁)는 제외.
# - 키워드 바로 뒤에 '해제·무혐의·적정' 같은 말이 오면 그 악재가 해소된 기사로 보고 반영하지 않는다.
_KST = dt.timezone(dt.timedelta(hours=9), "KST")

IGNORE_PHRASES = ["배임죄", "배임 혐의 무죄", "상장폐지 요건", "관리종목 지정 요건"]

# (키워드, 점수 변화, 치명적 여부)
RISK_KEYWORDS = [
    ("횡령", -30, True), ("배임", -30, True), ("감사의견", -30, True), ("의견거절", -40, True),
    ("상장폐지", -40, True), ("거래정지", -30, True), ("관리종목", -30, True),
    ("불성실공시", -20, True), ("압수수색", -20, True), ("분식회계", -30, True),
    ("유상증자", -15, False), ("전환사채", -10, False), ("CB 발행", -10, False),
    ("소송", -8, False), ("검찰", -10, False), ("과징금", -8, False), ("리콜", -8, False),
    ("적자전환", -12, False), ("어닝쇼크", -12, False), ("목표가 하향", -8, False),
    ("목표주가 하향", -8, False), ("하향 조정", -6, False), ("최대주주 변경", -8, False),
    ("파업", -5, False), ("블록딜", -6, False),
]
POSITIVE_KEYWORDS = [
    ("흑자전환", 8), ("최대 실적", 6), ("사상 최대", 6), ("어닝서프라이즈", 6),
    ("목표가 상향", 5), ("목표주가 상향", 5), ("수주", 4), ("공급계약", 4),
    ("자사주 매입", 6), ("자사주 소각", 8), ("배당 확대", 5), ("밸류업", 3),
]

# 악재 키워드 바로 뒤(같은 문장, NEGATION_WINDOW 글자 안)에 오면 '해소된 악재'로 보는 표현.
# '적정'은 '부적정'과 구분한다. '피해'(손해)는 '피하다'와 다르므로 넣지 않는다.
RISK_NEGATION = re.compile(
    r"해제|해소|무혐의|혐의\s?없|무죄|(?<!부)적정|피하|피했|모면|벗어|탈피|회피|면해|면했|"
    r"철회|취소|승소|기각|사실무근|불기소|우려\s?(?:해소|불식|일축)"
)
# 호재 키워드 뒤에 오면 무산된 호재로 보는 표현
POSITIVE_NEGATION = re.compile(r"철회|취소|무산|해지|불발|연기|실패")
NEGATION_WINDOW = 12
_SENTENCE_END = re.compile(r"[.…!?\n]|\.\.\.")

# 이름 바로 뒤에 와도 같은 회사로 보는 조사·접미 (첫 글자 기준)
_PARTICLE_START = set("은는이가을를의와과도만에로으측및서까보부랑엔")


def _name_variants(name: str) -> list[str]:
    """'한국타이어앤테크놀로지' 같은 긴 이름은 기사에서 줄여 쓰므로 앞부분도 허용."""
    base = name.replace(" ", "")
    variants = {name, base}
    if len(base) >= 6:
        variants.add(base[:4])
    return [v for v in variants if v]


def _is_word_char(ch: str) -> bool:
    return ch.isalnum()  # 한글·영문·숫자


def _title_mentions(title: str, name: str, variants: list[str], known: dict[str, list[str]]) -> bool:
    """제목이 이 회사(name)를 가리키는가.

    known: 상장사 이름의 첫 글자 → 이름 목록(긴 것부터). 비어 있으면 다른 회사 구분은 생략한다.
    """
    # 공백은 지우지 않는다: '삼성전자 직원'의 공백이 이름과 다음 말의 경계다
    text = title
    own = name
    for v in dict.fromkeys([name, *variants]):
        start = 0
        while (i := text.find(v, start)) != -1:
            start = i + 1
            # 1) 그 자리에서 시작하는 상장사 이름 중 가장 긴 것이 다른 회사면 그 회사 기사
            longest = next((n for n in known.get(text[i], []) if text.startswith(n, i)), None)
            if longest is not None and longest != own:
                continue
            # 2) 정식 이름 바로 뒤에 조사가 아닌 글자가 붙으면 계열사·약칭(예: 'CJ올리브', 'LG생건').
            #    줄임말(앞 4글자)은 원래 뒤에 글자가 이어지므로 이 검사를 하지 않는다.
            end = i + len(v)
            if v == own and end < len(text):
                nxt = text[end]
                if _is_word_char(nxt) and nxt not in _PARTICLE_START:
                    continue
            return True
    return False


def _build_known(known_names: Iterable[str] | None) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    if known_names is None:  # pandas Series도 받으므로 'or'로 검사하지 않는다
        return index
    for n in known_names:
        n = str(n)
        if n:
            index.setdefault(n[0], []).append(n)
    for lst in index.values():
        lst.sort(key=len, reverse=True)
    return index


def _active_mention(text: str, kw: str, negation: re.Pattern) -> bool:
    """text에 kw가 '해소되지 않은 채로' 한 번이라도 나오는가."""
    start = 0
    while (i := text.find(kw, start)) != -1:
        start = i + 1
        after = text[i + len(kw): i + len(kw) + NEGATION_WINDOW]
        cut = _SENTENCE_END.search(after)
        if cut:
            # 네이버가 긴 제목을 '관리종목 피...'처럼 자르는 경우: 잘린 '피'는 '피했다/피하려'로 본다
            truncated_avoid = after[cut.start():].startswith(("...", "…")) and after[:cut.start()].rstrip().endswith("피")
            after = after[:cut.start()]
            if truncated_avoid and negation is RISK_NEGATION:
                continue
        if not negation.search(after):
            return True
    return False


def analyze_news(items: list[dict], name: str = "", days: int = 30,
                 known_names: Iterable[str] | None = None, partial: bool = False) -> dict:
    """items: data_sources.get_news() 결과. 최근 days일 뉴스만 본다.
    name: 종목명. 주면 제목에 이름이 있는 기사만 반영한다(권장).
    known_names: 전체 상장사 이름. 주면 'SK'와 'SK하이닉스'처럼 이름이 겹치는 다른 회사 기사를 거른다(권장).
    partial: 데이터 제공처 한도 때문에 days일을 다 받지 못했는가(get_news_pack의 partial).

    반환: score(0~100, 기준 50), flags(치명적 위험), hits(제목별 감지 내역), count(최근 기사 수),
          coverage_days(실제로 확인한 기간, 일 단위)
    """
    now = dt.datetime.now(_KST).replace(tzinfo=None)  # 네이버 뉴스 시각은 한국 시간
    cutoff = now - dt.timedelta(days=days)
    recent = [n for n in items if n.get("일시") is not None and n["일시"] == n["일시"] and n["일시"] >= cutoff]
    coverage = float(days)
    if partial and recent:
        oldest = min(n["일시"] for n in recent)
        coverage = round(max(0.0, (now - oldest).total_seconds() / 86400), 1)
    names = _name_variants(name) if name else []
    known = _build_known(known_names)

    score = 50.0
    flags: set[str] = set()
    hits = []
    seen_kw: set[str] = set()  # 같은 사건이 여러 기사로 반복돼도 한 번만 반영

    for n in recent:
        title = n["제목"]
        if names and not _title_mentions(title, name, names, known):
            continue
        text = f"{title} {n['요약']}"
        for phrase in IGNORE_PHRASES:
            text = text.replace(phrase, "")
            title = title.replace(phrase, "")
        found = []
        for kw, delta, fatal in RISK_KEYWORDS:
            if _active_mention(text, kw, RISK_NEGATION):
                found.append((kw, delta))
                if kw not in seen_kw:
                    score += delta
                    seen_kw.add(kw)
                if fatal and _active_mention(title, kw, RISK_NEGATION):
                    flags.add(kw)
        for kw, delta in POSITIVE_KEYWORDS:
            if _active_mention(text, kw, POSITIVE_NEGATION):
                found.append((kw, delta))
                if kw not in seen_kw:
                    score += delta
                    seen_kw.add(kw)
        if found:
            hits.append({**n, "감지": ", ".join(f"{k}({d:+d})" for k, d in found)})

    return {
        "score": round(max(0.0, min(100.0, score)), 1),
        "flags": sorted(flags),
        "hits": hits,
        "count": len(recent),
        "coverage_days": coverage,
    }


def coverage_label(coverage_days: float, days: int = 30) -> str:
    """화면용: '최근 30일' 또는 '최근 약 1.2일(기사가 많아 일부만 확인)'."""
    if coverage_days is None or coverage_days != coverage_days or coverage_days >= days:
        return f"최근 {days}일"
    if coverage_days < 1:
        return f"최근 약 {max(1, round(coverage_days * 24))}시간"
    return f"최근 약 {coverage_days:.1f}일"
