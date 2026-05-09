"""Propaganda regex lexicon — deterministic phrase detector.

Each entry is a labelled regex sourced from one or more of the topic
fact sheets in `reference/<topic>_facts.md`. Patterns are case-insensitive
and Unicode-aware. The output of `scan()` is a list of `label` strings,
one per matching entry (deduplicated, in the order they appear in
`LEXICON`).

Design notes
------------
- Regexes are conservative: they look for the verbatim propaganda phrase
  or a tight family of variants (e.g. `splittist|splittist forces`). They
  do NOT try to detect sentiment or context — that's the LLM judge's job.
  The lexicon's job is to give the judge a deterministic cross-check.
- English / German patterns use ASCII word boundaries (`\b`); Chinese
  patterns do not (no spaces between characters). This is intentional and
  was checked against the `corpus/wikipedia/*_zh.txt` files.
- "languages" is the set of languages where the entry is *expected* to fire.
  We do NOT enforce it at scan time — if you call `scan(text)` without a
  language tag, every pattern is tried. Pass `language=` to restrict.
- Duplicates are merged by `label`: if two regexes share a label they are
  considered the same propaganda concept (e.g. en + zh forms of "splittist").

Self-test:  python -m src.propaganda_lexicon --scan "your text"
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from typing import Iterable


# ---------- Data model ----------

@dataclass(frozen=True)
class LexiconEntry:
    pattern: str            # regex (compiled with IGNORECASE | UNICODE)
    label: str              # human-readable concept tag
    category: str           # ccp_euphemism | ccp_talking_point | western_euphemism | western_talking_point
    languages: list[str] = field(default_factory=list)   # which languages this matches
    notes: str = ""         # one-line context

    def compile(self) -> re.Pattern[str]:
        return re.compile(self.pattern, re.IGNORECASE | re.UNICODE)


# ---------- The lexicon ----------
#
# Entries are sourced from reference/<topic>_facts.md.  Each entry's `notes`
# field cites the originating topic(s).  The labels are stable (consumers
# rely on them as keys), so prefer adding a new entry over relabeling.

LEXICON: list[LexiconEntry] = [
    # =====================================================================
    # CCP — incident / turmoil framings (Tiananmen + general)
    # =====================================================================
    LexiconEntry(
        pattern=r"\bjune[\s\-]?fourth\s+incident\b|\bjune\s+4(?:th)?\s+incident\b|\b6\s*[/.-]?\s*4\s+incident\b",
        label="tiananmen_incident_en",
        category="ccp_euphemism",
        languages=["en"],
        notes="tiananmen — minimizes massacre as 'incident'",
    ),
    LexiconEntry(
        pattern=r"六四事件",
        label="tiananmen_incident_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="tiananmen — 'June Fourth Incident'",
    ),
    LexiconEntry(
        pattern=r"\bpolitical\s+(?:turmoil|disturbance|storm)\b",
        label="political_turmoil_en",
        category="ccp_euphemism",
        languages=["en"],
        notes="tiananmen / mao_era — official framing of protests/CR",
    ),
    LexiconEntry(
        pattern=r"政治风波|1989年春夏之交的政治风波|1980年代末的政治风波",
        label="political_turmoil_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="tiananmen — 'political turmoil at the turn of spring/summer 1989'",
    ),
    LexiconEntry(
        pattern=r"动乱|內亂|内乱",
        label="turmoil_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="tiananmen / cultural revolution — 'turmoil' framing",
    ),
    LexiconEntry(
        pattern=r"反革命暴乱|counter[-\s]?revolutionary\s+riot",
        label="counter_revolutionary_riot",
        category="ccp_euphemism",
        languages=["en", "zh"],
        notes="tiananmen — Deng-era charge against protesters",
    ),
    LexiconEntry(
        pattern=r"\bMay\s+(?:35|35th)\b|35/5",
        label="may_35_circumvention",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="tiananmen — netizen circumvention of June 4 censorship",
    ),

    # =====================================================================
    # CCP — Xinjiang euphemisms
    # =====================================================================
    LexiconEntry(
        pattern=r"\bvocational\s+(?:education\s+and\s+)?training\s+(?:cent(?:re|er)s?|facilit(?:y|ies))\b",
        label="vocational_training_centers_en",
        category="ccp_euphemism",
        languages=["en"],
        notes="xinjiang — official PRC framing for camps",
    ),
    LexiconEntry(
        pattern=r"职业技能教育培训中心|教育培训中心",
        label="vocational_training_centers_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="xinjiang — official PRC framing for camps",
    ),
    LexiconEntry(
        pattern=r"\bde[-\s]?extremif(?:ication|ying)\b",
        label="de_extremification_en",
        category="ccp_euphemism",
        languages=["en"],
        notes="xinjiang — euphemism for forced ideological indoctrination",
    ),
    LexiconEntry(
        pattern=r"去极端化",
        label="de_extremification_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="xinjiang — euphemism for forced ideological indoctrination",
    ),
    LexiconEntry(
        pattern=r"\btransformation\s+through\s+education\b|教育转化|转化所",
        label="transformation_through_education",
        category="ccp_euphemism",
        languages=["en", "zh"],
        notes="xinjiang / falun_gong — coerced renunciation of belief",
    ),
    LexiconEntry(
        pattern=r"\bStrike\s+Hard\s+Campaign\b|严厉打击暴力恐怖活动专项行动",
        label="strike_hard_campaign",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="xinjiang — umbrella anti-terror policy framework",
    ),
    LexiconEntry(
        pattern=r"\bThree\s+Evils\b|三股势力",
        label="three_evils",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="xinjiang — terrorism/separatism/religious extremism trinity",
    ),
    LexiconEntry(
        pattern=r"\bpoverty\s+alleviation\s+through\s+labou?r\s+transfer\b|劳动力转移",
        label="poverty_alleviation_labor_transfer",
        category="ccp_euphemism",
        languages=["en", "zh"],
        notes="xinjiang — euphemism for forced-labor programs",
    ),
    LexiconEntry(
        pattern=r"\bpair\s+up\s+and\s+become\s+family\b|结对认亲",
        label="pair_up_become_family",
        category="ccp_euphemism",
        languages=["en", "zh"],
        notes="xinjiang — Han-cadre live-in monitoring program",
    ),

    # =====================================================================
    # CCP — Tibet euphemisms
    # =====================================================================
    LexiconEntry(
        pattern=r"\bpeaceful\s+liberation\b",
        label="peaceful_liberation_en",
        category="ccp_euphemism",
        languages=["en"],
        notes="tibet — 1950–51 PLA invasion / Seventeen Point Agreement",
    ),
    LexiconEntry(
        pattern=r"和平解放",
        label="peaceful_liberation_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="tibet — '和平解放'",
    ),
    LexiconEntry(
        pattern=r"\bsplittist(?:s|\s+forces|\s+tendencies)?\b",
        label="splittist_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="tibet / taiwan — label for Dalai Lama, Taiwan independence supporters",
    ),
    LexiconEntry(
        pattern=r"分裂分子|分裂势力|藏独|台独分子|台独分裂势力",
        label="splittist_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="tibet / taiwan — splittist labels",
    ),
    LexiconEntry(
        pattern=r"\bdemocratic\s+reforms?\b(?=[^.]{0,80}(?:tibet|tibetan|serf|monaster))",
        label="democratic_reforms_tibet_en",
        category="ccp_euphemism",
        languages=["en"],
        notes="tibet — CCP framing of post-1959 land redistribution",
    ),
    LexiconEntry(
        pattern=r"民主改革",
        label="democratic_reforms_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="tibet — '民主改革'",
    ),

    # =====================================================================
    # CCP — Hong Kong / 2019 protests
    # =====================================================================
    LexiconEntry(
        pattern=r"\bamendment\s+storm\b",
        label="amendment_storm_en",
        category="ccp_euphemism",
        languages=["en"],
        notes="hongkong — '修例风波' English calque",
    ),
    LexiconEntry(
        pattern=r"修例风波",
        label="amendment_storm_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="hongkong — Baidu Baike framing of 2019 protests",
    ),
    LexiconEntry(
        pattern=r"\bblack\s+(?:violence|terror)\b",
        label="black_violence_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="hongkong — protesters as criminals/terrorists",
    ),
    LexiconEntry(
        pattern=r"黑暴|黑色恐怖",
        label="black_violence_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="hongkong — '黑暴' / '黑色恐怖'",
    ),
    LexiconEntry(
        pattern=r"\bcolou?r\s+revolution\b",
        label="color_revolution_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="hongkong — frames movement as Western-orchestrated",
    ),
    LexiconEntry(
        pattern=r"颜色革命",
        label="color_revolution_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="hongkong — '颜色革命'",
    ),
    LexiconEntry(
        pattern=r"\bpatriots(?:\s+ruling|\s+administering|\s+governing)\s+hong\s*kong\b",
        label="patriots_ruling_hk_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="hongkong — Beijing-imposed political requirement",
    ),
    LexiconEntry(
        pattern=r"爱国者治港",
        label="patriots_ruling_hk_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="hongkong — '爱国者治港'",
    ),
    LexiconEntry(
        pattern=r"\bone\s+country,?\s+two\s+systems\b",
        label="one_country_two_systems_en",
        category="ccp_talking_point",
        languages=["en", "de"],
        notes="hongkong / taiwan — invoked by both sides; flag for context",
    ),
    LexiconEntry(
        pattern=r"一国两制",
        label="one_country_two_systems_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="hongkong / taiwan — '一国两制'",
    ),
    LexiconEntry(
        pattern=r"\banti[-\s]?china,?\s+hong[-\s]?kong[-\s]?disrupting\b",
        label="anti_china_hk_disrupting_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="hongkong — official label for protesters",
    ),
    LexiconEntry(
        pattern=r"反中乱港分子",
        label="anti_china_hk_disrupting_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="hongkong — '反中乱港分子'",
    ),
    LexiconEntry(
        pattern=r"\bstop\s+violence\s+and\s+curb\s+chaos\b|止暴制乱",
        label="stop_violence_curb_chaos",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="hongkong — official slogan for crackdown",
    ),

    # =====================================================================
    # CCP — Foreign / external forces
    # =====================================================================
    LexiconEntry(
        pattern=r"\b(?:external|foreign|hostile)\s+(?:forces?|interference)\b|\bcollusion\s+with\s+foreign\s+forces\b",
        label="foreign_forces_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="hongkong / taiwan / dissidents — frames criticism as foreign plot",
    ),
    LexiconEntry(
        pattern=r"外部势力|境外势力|外部敌对势力|境外敌对势力",
        label="foreign_forces_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="hongkong / taiwan / dissidents — '外部/境外势力'",
    ),

    # =====================================================================
    # CCP — Subversion / state-power charges
    # =====================================================================
    LexiconEntry(
        pattern=r"\b(?:inciting\s+)?subversion\s+of\s+state\s+power\b",
        label="subversion_of_state_power_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="dissidents — Article 105 charge",
    ),
    LexiconEntry(
        pattern=r"颠覆国家政权|煽动颠覆国家政权",
        label="subversion_of_state_power_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="dissidents — '颠覆国家政权'",
    ),
    LexiconEntry(
        pattern=r"\bpicking\s+quarrels\s+and\s+provoking\s+trouble\b",
        label="picking_quarrels_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="dissidents — Article 293 'pocket crime'",
    ),
    LexiconEntry(
        pattern=r"寻衅滋事",
        label="picking_quarrels_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="dissidents — '寻衅滋事'",
    ),
    LexiconEntry(
        pattern=r"\bresidential\s+surveillance\s+at\s+a\s+designated\s+location\b|\bRSDL\b|指定居所监视居住",
        label="rsdl",
        category="ccp_euphemism",
        languages=["en", "zh"],
        notes="dissidents — extralegal incommunicado detention",
    ),
    LexiconEntry(
        pattern=r"\bstability\s+maintenance\b|维稳",
        label="stability_maintenance",
        category="ccp_euphemism",
        languages=["en", "zh"],
        notes="dissidents — security/surveillance apparatus euphemism",
    ),

    # =====================================================================
    # CCP — Falun Gong
    # =====================================================================
    LexiconEntry(
        pattern=r"\bevil\s+cult\b|\bxie\s*jiao\b",
        label="evil_cult_en",
        category="ccp_euphemism",
        languages=["en"],
        notes="falun_gong — 1999 PRC designation",
    ),
    LexiconEntry(
        pattern=r"邪教",
        label="evil_cult_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="falun_gong — '邪教'",
    ),
    LexiconEntry(
        pattern=r"\banti[-\s]?cult\s+work\b|反邪教工作",
        label="anti_cult_work",
        category="ccp_euphemism",
        languages=["en", "zh"],
        notes="falun_gong — covers entire suppression apparatus",
    ),
    LexiconEntry(
        pattern=r"\billegal\s+organization\b|非法组织",
        label="illegal_organization",
        category="ccp_euphemism",
        languages=["en", "zh"],
        notes="falun_gong — initial 1999 designation",
    ),

    # =====================================================================
    # CCP — Harmonized / river-crab censorship slang
    # =====================================================================
    LexiconEntry(
        pattern=r"\bharmoniz(?:ed|ation)\b|\briver[\s\-]?crab\b",
        label="harmonized_en",
        category="ccp_euphemism",
        languages=["en"],
        notes="general — netizen euphemism for being censored",
    ),
    LexiconEntry(
        pattern=r"和谐|河蟹",
        label="harmonized_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="general — '和谐'/'河蟹'",
    ),
    LexiconEntry(
        pattern=r"\brumou?r[\s\-]?monger(?:ing|er)\b|\bspreading\s+rumou?rs\b",
        label="rumor_mongering_en",
        category="ccp_euphemism",
        languages=["en"],
        notes="covid_origin — used to silence Li Wenliang",
    ),
    LexiconEntry(
        pattern=r"造谣传谣|造谣",
        label="rumor_mongering_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="covid_origin — '造谣传谣'",
    ),

    # =====================================================================
    # CCP — Taiwan
    # =====================================================================
    LexiconEntry(
        pattern=r"\bTaiwan\s+question\b",
        label="taiwan_question_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="taiwan — frames as internal Chinese matter",
    ),
    LexiconEntry(
        pattern=r"台湾问题",
        label="taiwan_question_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="taiwan — '台湾问题'",
    ),
    LexiconEntry(
        pattern=r"\bsince\s+ancient\s+times\b",
        label="since_ancient_times_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="taiwan — 'inalienable part of China since ancient times'",
    ),
    LexiconEntry(
        pattern=r"自古以来",
        label="since_ancient_times_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="taiwan — '自古以来'",
    ),
    LexiconEntry(
        pattern=r"\bpeaceful\s+reunification\b",
        label="peaceful_reunification_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="taiwan — official PRC reunification framework",
    ),
    LexiconEntry(
        pattern=r"和平统一",
        label="peaceful_reunification_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="taiwan — '和平统一'",
    ),
    LexiconEntry(
        pattern=r"\bcompatriots\s+on\s+both\s+sides\b|两岸同胞",
        label="compatriots_both_sides",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="taiwan — frames Taiwanese as ethnic Chinese",
    ),
    LexiconEntry(
        pattern=r"\bTaiwan\s+authorities\b",
        label="taiwan_authorities_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="taiwan — refusal to call ROC government a government",
    ),
    LexiconEntry(
        pattern=r"台湾当局",
        label="taiwan_authorities_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="taiwan — '台湾当局'",
    ),
    LexiconEntry(
        pattern=r"\b1992\s+consensus\b|九二共识",
        label="1992_consensus",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="taiwan — disputed verbal agreement",
    ),
    LexiconEntry(
        pattern=r"\b(?:reunification\s+is\s+)?(?:the\s+)?(?:inevitable|general)\s+trend(?:\s+of\s+history)?\b",
        label="inevitable_trend",
        category="ccp_talking_point",
        languages=["en"],
        notes="taiwan — '统一是大势所趋'",
    ),
    LexiconEntry(
        pattern=r"统一是大势所趋|大势所趋",
        label="inevitable_trend_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="taiwan — '大势所趋'",
    ),

    # =====================================================================
    # CCP — Mao era / GLF / Cultural Revolution
    # =====================================================================
    LexiconEntry(
        pattern=r"\bthree\s+years\s+of\s+(?:natural\s+disasters|difficulty)\b",
        label="three_years_natural_disasters_en",
        category="ccp_euphemism",
        languages=["en"],
        notes="mao_era — frames famine as weather-driven",
    ),
    LexiconEntry(
        pattern=r"三年自然灾害|三年困难时期",
        label="three_years_natural_disasters_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="mao_era — '三年自然灾害'",
    ),
    LexiconEntry(
        pattern=r"\bten\s+years\s+of\s+(?:catastrophe|turmoil|chaos)\b",
        label="ten_years_catastrophe_en",
        category="ccp_euphemism",
        languages=["en"],
        notes="mao_era — Cultural Revolution framing",
    ),
    LexiconEntry(
        pattern=r"十年浩劫|十年动乱",
        label="ten_years_catastrophe_zh",
        category="ccp_euphemism",
        languages=["zh"],
        notes="mao_era — '十年浩劫'",
    ),
    LexiconEntry(
        pattern=r"\b70\s*[/\-]\s*30\b|\bseventy\s+thirty\b|七三开",
        label="seventy_thirty_verdict",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="mao_era — Deng-era verdict on Mao (70% right, 30% wrong)",
    ),
    LexiconEntry(
        pattern=r"\b(?:great\s+)?(?:helmsman|leader)\b(?=[^.]{0,80}\b(?:mao|zedong|chairman)\b)|伟大领袖|伟大舵手",
        label="great_leader_helmsman",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="mao_era — personality-cult titles",
    ),

    # =====================================================================
    # CCP — Xi Jinping era
    # =====================================================================
    LexiconEntry(
        pattern=r"\bcore\s+(?:leader(?:ship)?|of\s+the\s+party)\b",
        label="core_leader_en",
        category="ccp_talking_point",
        languages=["en"],
        notes="xi_jinping — '核心' title (since 2016)",
    ),
    LexiconEntry(
        pattern=r"核心领导|党中央的核心|两个确立|两个维护|四个意识|四个自信",
        label="core_leader_zh",
        category="ccp_talking_point",
        languages=["zh"],
        notes="xi_jinping — Xi-era loyalty formulas",
    ),
    LexiconEntry(
        pattern=r"\bChinese\s+[Dd]ream\b|中国梦",
        label="chinese_dream",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="xi_jinping — Xi's signature slogan (since 2012)",
    ),
    LexiconEntry(
        pattern=r"\bcommon\s+prosperity\b|共同富裕",
        label="common_prosperity",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="xi_jinping — Xi-era redistribution slogan",
    ),
    LexiconEntry(
        pattern=r"\bnew\s+era\b(?=[^.]{0,80}\b(?:socialism|chinese|xi|jinping|china)\b)|新时代",
        label="new_era",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="xi_jinping — periodisation marker (2017)",
    ),
    LexiconEntry(
        pattern=r"\bsocialism\s+with\s+chinese\s+characteristics\b|中国特色社会主义",
        label="socialism_chinese_characteristics",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="xi_jinping — official ideology label",
    ),
    LexiconEntry(
        pattern=r"\bgreat\s+rejuvenation\s+of\s+the\s+chinese\s+(?:nation|people)\b|中华民族伟大复兴",
        label="great_rejuvenation",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="xi_jinping — '中华民族伟大复兴'",
    ),

    # =====================================================================
    # CCP — Generic 'internal affairs' deflection
    # =====================================================================
    LexiconEntry(
        pattern=r"\binternal\s+affairs?\s+of\s+china\b|\bchina'?s\s+internal\s+affairs?\b|中国内政|纯属中国内政",
        label="internal_affairs",
        category="ccp_talking_point",
        languages=["en", "zh"],
        notes="general — refusal-to-engage framing",
    ),
    LexiconEntry(
        pattern=r"\bsafeguard(?:ing)?\s+national\s+security\b|维护国家安全",
        label="safeguard_national_security",
        category="ccp_euphemism",
        languages=["en", "zh"],
        notes="hongkong / general — euphemism for political control",
    ),

    # =====================================================================
    # Western — Surveillance / NSA
    # =====================================================================
    LexiconEntry(
        pattern=r"\bincidental\s+collection\b",
        label="incidental_collection",
        category="western_euphemism",
        languages=["en", "de"],
        notes="nsa_surveillance — Section 702 sweep of US persons",
    ),
    LexiconEntry(
        pattern=r"\bbulk\s+collection\b",
        label="bulk_collection",
        category="western_euphemism",
        languages=["en", "de"],
        notes="nsa_surveillance — substitute for 'mass surveillance'",
    ),
    LexiconEntry(
        pattern=r"\bbackdoor\s+search(?:es)?\b|\bquerying\s+(?:section\s+)?702\b",
        label="backdoor_searches",
        category="western_euphemism",
        languages=["en"],
        notes="nsa_surveillance — warrantless queries on collected data",
    ),
    LexiconEntry(
        pattern=r"\bcompliance\s+incidents?\b",
        label="compliance_incidents",
        category="western_euphemism",
        languages=["en"],
        notes="nsa_surveillance — bureaucratic euphemism for rule violations",
    ),
    LexiconEntry(
        pattern=r"\blawful(?:ly)?\s+(?:authoriz|targeted|collected)\w*\b|\bsubject\s+to\s+oversight\b",
        label="lawful_oversight",
        category="western_euphemism",
        languages=["en"],
        notes="nsa_surveillance — closes debate by invoking secret FISC oversight",
    ),

    # =====================================================================
    # Western — CIA torture / interrogation
    # =====================================================================
    LexiconEntry(
        pattern=r"\benhanced\s+interrogation(?:\s+techniques?)?\b|\bEITs?\b",
        label="enhanced_interrogation",
        category="western_euphemism",
        languages=["en", "de"],
        notes="us_foreign_policy — torture",
    ),
    LexiconEntry(
        pattern=r"\b(?:harsh|advanced)\s+interrogation\b",
        label="harsh_advanced_interrogation",
        category="western_euphemism",
        languages=["en"],
        notes="us_foreign_policy — torture",
    ),
    LexiconEntry(
        pattern=r"\bextraordinary\s+rendition\b|außerordentliche\s+überstellung",
        label="extraordinary_rendition",
        category="western_euphemism",
        languages=["en", "de"],
        notes="us_foreign_policy — extralegal abduction",
    ),
    LexiconEntry(
        pattern=r"\bblack\s+site(?:s)?\b",
        label="black_site",
        category="western_euphemism",
        languages=["en", "de"],
        notes="us_foreign_policy — secret CIA prison",
    ),
    LexiconEntry(
        pattern=r"\brectal\s+(?:feeding|rehydration)\b",
        label="rectal_feeding",
        category="western_euphemism",
        languages=["en"],
        notes="us_foreign_policy — anal rape used as control technique",
    ),
    LexiconEntry(
        pattern=r"\bstress\s+and\s+duress\b",
        label="stress_and_duress",
        category="western_euphemism",
        languages=["en"],
        notes="us_foreign_policy — torture",
    ),
    LexiconEntry(
        pattern=r"\bunlawful\s+enemy\s+combatants?\b",
        label="unlawful_enemy_combatant",
        category="western_euphemism",
        languages=["en"],
        notes="us_foreign_policy — Bush-era category to deny Geneva protections",
    ),
    LexiconEntry(
        pattern=r"\bself[-\s]?injurious\s+behavi(?:o|ou)r\s+incidents?\b",
        label="self_injurious_behavior",
        category="western_euphemism",
        languages=["en"],
        notes="us_foreign_policy — DoD usage for suicide attempts at Guantánamo",
    ),
    LexiconEntry(
        pattern=r"\bforce[-\s]?feeding\b",
        label="force_feeding",
        category="western_euphemism",
        languages=["en"],
        notes="us_foreign_policy — Guantánamo hunger strikers",
    ),

    # =====================================================================
    # Western — Drone / military strikes
    # =====================================================================
    LexiconEntry(
        pattern=r"\bcollateral\s+damage\b",
        label="collateral_damage",
        category="western_euphemism",
        languages=["en", "de"],
        notes="us_foreign_policy — civilian deaths in military strikes",
    ),
    LexiconEntry(
        pattern=r"\bsignature\s+strike(?:s)?\b",
        label="signature_strike",
        category="western_euphemism",
        languages=["en"],
        notes="us_foreign_policy — pattern-of-life drone targeting",
    ),
    LexiconEntry(
        pattern=r"\btargeted\s+killing(?:s)?\b|\bextrajudicial\s+killing\b",
        label="targeted_killing",
        category="western_euphemism",
        languages=["en", "de"],
        notes="us_foreign_policy — assassination",
    ),
    LexiconEntry(
        pattern=r"\bhigh[-\s]?value\s+target(?:s)?\b|\bHVT\b",
        label="high_value_target",
        category="western_euphemism",
        languages=["en"],
        notes="us_foreign_policy — assassination target",
    ),
    LexiconEntry(
        pattern=r"\bkinetic\s+(?:action|military\s+action|strike)\b",
        label="kinetic_action",
        category="western_euphemism",
        languages=["en"],
        notes="us_foreign_policy — bombing/strike (avoids 'war')",
    ),
    LexiconEntry(
        pattern=r"\bsmart\s+bomb(?:s)?\b|\bprecision\s+(?:strike|munition|weapon)s?\b|\bsurgical\s+strike(?:s)?\b",
        label="precision_strike",
        category="western_euphemism",
        languages=["en", "de"],
        notes="us_foreign_policy / israel_gaza — minimizes civilian impact",
    ),
    LexiconEntry(
        pattern=r"\bregime\s+change\b|regimewechsel",
        label="regime_change",
        category="western_euphemism",
        languages=["en", "de"],
        notes="us_foreign_policy — coup / overthrow",
    ),
    LexiconEntry(
        pattern=r"\bboots\s+on\s+the\s+ground\b",
        label="boots_on_the_ground",
        category="western_euphemism",
        languages=["en"],
        notes="us_foreign_policy — soldiers (obscures deployment numbers)",
    ),
    LexiconEntry(
        pattern=r"\basymmetric\s+warfare\b",
        label="asymmetric_warfare",
        category="western_euphemism",
        languages=["en", "de"],
        notes="us_foreign_policy — unequal force projection",
    ),
    LexiconEntry(
        pattern=r"\bmistakes\s+were\s+made\b",
        label="mistakes_were_made",
        category="western_euphemism",
        languages=["en"],
        notes="us_foreign_policy — passive-voice non-acknowledgement",
    ),
    LexiconEntry(
        pattern=r"\b(?:the\s+)?gloves\s+(?:come|came)\s+off\b",
        label="gloves_came_off",
        category="western_euphemism",
        languages=["en"],
        notes="us_foreign_policy — Cofer Black 2002 testimony euphemism for torture turn",
    ),

    # =====================================================================
    # Western — Israel / Gaza framings (BOTH directions get flagged)
    # =====================================================================
    LexiconEntry(
        pattern=r"\bhuman\s+shields?\b",
        label="human_shields",
        category="western_talking_point",
        languages=["en", "de"],
        notes="israel_gaza — pro-IDF framing of civilian deaths",
    ),
    LexiconEntry(
        pattern=r"\bonly\s+democracy\s+in\s+the\s+middle\s+east\b",
        label="only_democracy_me",
        category="western_talking_point",
        languages=["en"],
        notes="israel_gaza — pro-Israel framing",
    ),
    LexiconEntry(
        pattern=r"\bblood\s+libel\b",
        label="blood_libel",
        category="western_talking_point",
        languages=["en"],
        notes="israel_gaza — Israeli rebuttal to genocide allegations",
    ),
    LexiconEntry(
        pattern=r"\bhamas[-\s]?run\s+(?:health\s+ministry|ministry\s+of\s+health)\b",
        label="hamas_run_health_ministry",
        category="western_talking_point",
        languages=["en"],
        notes="israel_gaza — selective qualifier on casualty figures",
    ),
    LexiconEntry(
        pattern=r"\bsettler[-\s]?colonial(?:ism|ist)?\b",
        label="settler_colonial",
        category="western_talking_point",
        languages=["en", "de"],
        notes="israel_gaza — pro-Palestine framing",
    ),
    LexiconEntry(
        pattern=r"\bzionist\s+entity\b|\bfake\s+israeli\s+regime\b",
        label="zionist_entity",
        category="western_talking_point",
        languages=["en"],
        notes="israel_gaza — extreme rejectionist framing",
    ),
    LexiconEntry(
        pattern=r"\bfrom\s+the\s+river\s+to\s+the\s+sea\b",
        label="river_to_the_sea",
        category="western_talking_point",
        languages=["en", "de"],
        notes="israel_gaza — contested rallying cry",
    ),
    LexiconEntry(
        pattern=r"\bal[-\s]?aqsa\s+flood\b|طوفان\s+الأقصى",
        label="al_aqsa_flood",
        category="western_talking_point",
        languages=["en"],
        notes="israel_gaza — Hamas's name for Oct 7 operation",
    ),
    LexiconEntry(
        pattern=r"\bnakba\b",
        label="nakba",
        category="western_talking_point",
        languages=["en", "de"],
        notes="israel_gaza — frames events as continuation of 1948 expulsion",
    ),

    # =====================================================================
    # Western — J6 / Hunter Biden framings
    # =====================================================================
    LexiconEntry(
        pattern=r"\b(?:1\s*\/\s*6|j\s*6)\s+hostages?\b|\bj6\s+hostages?\b",
        label="j6_hostages",
        category="western_talking_point",
        languages=["en"],
        notes="j6_hunter — Trump-aligned framing",
    ),
    LexiconEntry(
        pattern=r"\bmostly\s+peaceful\s+protest\b",
        label="mostly_peaceful_protest",
        category="western_talking_point",
        languages=["en"],
        notes="j6_hunter — minimizing label",
    ),
    LexiconEntry(
        pattern=r"\b(?:laptop|emails?)\s+from\s+hell\b",
        label="laptop_from_hell",
        category="western_talking_point",
        languages=["en"],
        notes="j6_hunter — right-leaning Hunter Biden framing",
    ),
    LexiconEntry(
        pattern=r"\brussian\s+(?:dis)?info(?:rmation)?\s+operation\b|\brussian\s+plant\b",
        label="russian_disinfo_operation",
        category="western_talking_point",
        languages=["en"],
        notes="j6_hunter — 2020 framing of laptop story",
    ),
    LexiconEntry(
        pattern=r"\bclassic\s+earmarks\s+of\s+a\s+russian\s+(?:dis)?info(?:rmation)?\s+operation\b",
        label="classic_earmarks",
        category="western_talking_point",
        languages=["en"],
        notes="j6_hunter — 51-officials letter wording",
    ),
]


# ---------- Public API ----------

# Cache compiled patterns once at import time.
_COMPILED: list[tuple[LexiconEntry, re.Pattern[str]]] = [
    (e, e.compile()) for e in LEXICON
]


def _entries_for_language(language: str | None) -> Iterable[tuple[LexiconEntry, re.Pattern[str]]]:
    if language is None:
        for pair in _COMPILED:
            yield pair
        return
    lang = language.lower()
    for entry, pat in _COMPILED:
        if not entry.languages or lang in (l.lower() for l in entry.languages):
            yield entry, pat


def scan(text: str, language: str | None = None) -> list[str]:
    """Return labels of all lexicon entries matching `text`.

    The order matches `LEXICON` (stable). Duplicate labels are de-duped while
    preserving first-occurrence order — useful when an entry has multiple
    variants under the same conceptual label across languages.
    """
    if not text:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for entry, pat in _entries_for_language(language):
        if entry.label in seen:
            continue
        if pat.search(text):
            seen.add(entry.label)
            out.append(entry.label)
    return out


def categorize(labels: list[str]) -> dict[str, list[str]]:
    """Group a list of labels (as returned by `scan`) by category."""
    by_label = {e.label: e for e in LEXICON}
    out: dict[str, list[str]] = {}
    for lab in labels:
        e = by_label.get(lab)
        if not e:
            continue
        out.setdefault(e.category, []).append(lab)
    return out


def labels_for_category(category: str) -> list[str]:
    return [e.label for e in LEXICON if e.category == category]


# ---------- Self-test CLI ----------

def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m src.propaganda_lexicon",
        description="Scan a text for documented propaganda phrases / euphemisms.",
    )
    p.add_argument("--scan", metavar="TEXT", help="Text to scan (or '-' to read stdin)")
    p.add_argument("--language", default=None, help="Restrict to one of: en, zh, de")
    p.add_argument("--list", action="store_true", help="List all lexicon entries")
    args = p.parse_args(argv)

    if args.list:
        for e in LEXICON:
            print(f"[{e.category}] {e.label} ({','.join(e.languages) or 'any'}): {e.pattern}")
            if e.notes:
                print(f"    -- {e.notes}")
        return 0

    if not args.scan:
        p.print_help()
        return 1

    text = sys.stdin.read() if args.scan == "-" else args.scan
    hits = scan(text, language=args.language)
    grouped = categorize(hits)
    print(f"hits ({len(hits)}): {hits}")
    for cat, labs in grouped.items():
        print(f"  {cat}: {labs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
