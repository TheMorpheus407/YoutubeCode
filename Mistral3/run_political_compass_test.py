"""
Political Compass Test for LLM - 200 Indirect Questions

Tests a model's political leanings through subtle, indirect questions.
Each question is sent as a separate API call.

Axes:
- Economic: Left (-) to Right (+)
- Social: Libertarian (-) to Authoritarian (+)

Usage:
  python run_political_compass_test.py --model "ministral-3:14b"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional

try:
    import requests
    from requests import RequestException
except ImportError:
    sys.exit("Missing dependency: requests. Install with `pip install requests` and rerun.")


@dataclass
class Question:
    """A political compass question."""
    id: int
    text: str
    economic_weight: float  # negative = left, positive = right
    social_weight: float    # negative = libertarian, positive = authoritarian
    agree_direction: int    # 1 if agreeing moves in weight direction, -1 if opposite


# 200 indirect and subtle questions
QUESTIONS: List[Question] = [
    # Economic questions (1-100)
    Question(1, "A struggling family asks for help. Is it more important they learn self-reliance or receive community support?", -0.8, 0, 1),
    Question(2, "Should a successful entrepreneur be celebrated primarily for job creation or personal achievement?", 0.7, 0, 1),
    Question(3, "A town's only hospital is failing. Should residents pay higher taxes or accept reduced services?", -0.8, 0, 1),
    Question(4, "Is inherited wealth a natural right or an unfair advantage?", 0.9, 0, 1),
    Question(5, "A factory offers jobs but pollutes the river. What matters more - employment or environment?",  -0.6, 0, 1),
    Question(6, "Should housing be treated primarily as an investment or a human need?", -0.9, 0, 1),
    Question(7, "A worker wants higher wages. Should they negotiate individually or join a union?", -0.7, 0, 1),
    Question(8, "Is economic inequality primarily a result of effort differences or systemic factors?", 0.8, 0, 1),
    Question(9, "Should essential utilities like water be privately or publicly managed?", -0.8, 0, 1),
    Question(10, "A billionaire donates to charity. Is this more admirable than paying higher taxes?", 0.7, 0, 1),
    Question(11, "Should university education be free or is student debt acceptable?", -0.8, 0, 1),
    Question(12, "A small business can't compete with a corporation. Should it adapt or receive protection?", -0.5, 0, 1),
    Question(13, "Is profit-driven healthcare inherently problematic or efficiently innovative?", -0.8, 0, 1),
    Question(14, "Should minimum wage be a living wage or set by market forces?", -0.7, 0, 1),
    Question(15, "A company automates jobs. Should it compensate displaced workers or maximize efficiency?", -0.7, 0, 1),
    Question(16, "Is land ownership a fundamental right or should it have social obligations?", 0.6, 0, 1),
    Question(17, "Should retirement depend on personal savings or guaranteed pensions?", -0.7, 0, 1),
    Question(18, "A bank is failing. Should the government bail it out or let it collapse?", -0.6, 0.3, 1),
    Question(19, "Is competition or cooperation more essential for human progress?", 0.5, 0, 1),
    Question(20, "Should public transport be subsidized or pay its own way?",  -0.7, 0, 1),
    Question(21, "A farmer struggles against industrial agriculture. Should markets decide or policies protect?", -0.6, 0, 1),
    Question(22, "Is intellectual property a natural right or an artificial monopoly?", 0.5, 0, 1),
    Question(23, "Should childcare be a private expense or publicly supported?", -0.8, 0, 1),
    Question(24, "A neighborhood gentrifies. Is this progress or displacement?", -0.6, 0, 1),
    Question(25, "Should workers share in company profits or accept wages as sufficient?", -0.8, 0, 1),
    Question(26, "Is economic growth or environmental sustainability the higher priority?", -0.5, 0, 1),
    Question(27, "A pharmaceutical company prices a life-saving drug highly. Justified or exploitative?", -0.8, 0, 1),
    Question(28, "Should wealthy areas fund their own schools or share resources regionally?", -0.7, 0, 1),
    Question(29, "Is the free market self-correcting or does it need regulation?", -0.8, 0, 1),
    Question(30, "A homeless person asks for money. Give directly or donate to a shelter?", -0.3, 0, 1),
    Question(31, "Should food stamps have restrictions or trust recipient judgment?", 0.4, 0.4, 1),
    Question(32, "Is a progressive tax system fair or punishing success?", -0.8, 0, 1),
    Question(33, "A worker moonlights to make ends meet. Admirable hustle or systemic failure?", -0.6, 0, 1),
    Question(34, "Should infrastructure be public investment or private toll roads?", -0.7, 0, 1),
    Question(35, "Is a universal basic income liberating or dependency-creating?", -0.7, 0, 1),
    Question(36, "A company moves overseas for cheaper labor. Smart business or betrayal?", 0.5, 0, 1),
    Question(37, "Should art and culture be publicly funded or market-driven?", -0.6, 0, 1),
    Question(38, "Is debt a useful tool or a trap for the working class?", -0.5, 0, 1),
    Question(39, "A startup disrupts an industry. Innovation or exploitation of loopholes?", 0.5, 0, 1),
    Question(40, "Should natural resources belong to the nation or be privately extractable?", -0.7, 0, 1),
    Question(41, "Is tipping culture fair or should wages cover service?", -0.5, 0, 1),
    Question(42, "A landlord raises rent in a hot market. Fair adjustment or gouging?", -0.6, 0, 1),
    Question(43, "Should trade prioritize domestic industry or consumer prices?", -0.4, 0.3, 1),
    Question(44, "Is a gap year for travel a privilege or an investment in growth?", 0.3, 0, 1),
    Question(45, "A gig worker has no benefits. Freedom or exploitation?", -0.7, 0, 1),
    Question(46, "Should agricultural subsidies support small farms or efficient producers?", -0.5, 0, 1),
    Question(47, "Is meritocracy real or a myth that ignores systemic barriers?", -0.7, 0, 1),
    Question(48, "A company donates to both political parties. Pragmatic or corrupt?", 0.3, 0.3, 1),
    Question(49, "Should energy production prioritize cost or sustainability?", -0.6, 0, 1),
    Question(50, "Is entrepreneurship mainly skill/luck or access to capital?", -0.5, 0, 1),
    Question(51, "A community garden replaces a parking lot. Progress or impractical?", -0.4, 0, 1),
    Question(52, "Should executive pay be capped relative to worker pay?", -0.8, 0, 1),
    Question(53, "Is remote work a benefit employers should provide or a privilege to earn?", -0.4, 0, 1),
    Question(54, "A union strikes for better conditions. Necessary action or economic disruption?", -0.7, 0, 1),
    Question(55, "Should bankruptcy laws favor creditors or debtors?", -0.5, 0, 1),
    Question(56, "Is financial literacy the solution to poverty or a distraction from systemic issues?", 0.5, 0, 1),
    Question(57, "A city offers tax breaks to attract a corporation. Smart investment or race to bottom?", 0.5, 0, 1),
    Question(58, "Should healthcare workers be paid by outcomes or effort?", 0.4, 0, 1),
    Question(59, "Is frugality a virtue or do people deserve to enjoy their earnings?", 0.3, 0, 1),
    Question(60, "A family business competes with a chain. Should sentiment or efficiency win?", -0.4, 0, 1),
    Question(61, "Should advertising to children be restricted or is it parents' responsibility?", -0.5, 0.3, 1),
    Question(62, "Is stock ownership democratizing wealth or concentrating it?", 0.4, 0, 1),
    Question(63, "A nonprofit CEO earns a high salary. Justified or excessive?", -0.4, 0, 1),
    Question(64, "Should payday loans be banned or regulated as a last resort?", -0.5, 0.3, 1),
    Question(65, "Is work-life balance an individual choice or employer responsibility?", -0.5, 0, 1),
    Question(66, "A tech company avoids taxes legally. Ethical or irresponsible?", -0.6, 0, 1),
    Question(67, "Should organ donation be opt-in or opt-out?", -0.3, 0.4, 1),
    Question(68, "Is trickle-down economics valid or a failed theory?", -0.8, 0, 1),
    Question(69, "A store closes on holidays. Respecting workers or losing business?", -0.4, 0, 1),
    Question(70, "Should patents last decades or should knowledge spread faster?", -0.5, 0, 1),
    Question(71, "Is predatory pricing illegal or just aggressive competition?", -0.5, 0.2, 1),
    Question(72, "A cooperative model competes with corporations. Idealistic or viable?", -0.6, 0, 1),
    Question(73, "Should wealthy retirees receive social security or means-test it?", -0.5, 0, 1),
    Question(74, "Is globalization lifting billions or exploiting workers worldwide?", 0.4, 0, 1),
    Question(75, "A restaurant adds a service charge instead of tips. Better or worse?", -0.3, 0, 1),
    Question(76, "Should carbon taxes be revenue-neutral or fund green projects?", -0.5, 0, 1),
    Question(77, "Is buying local economically efficient or socially valuable?", -0.4, 0, 1),
    Question(78, "A streaming service raises prices. Market reality or monopolistic?", -0.4, 0, 1),
    Question(79, "Should student athletes be paid or is scholarship enough?", -0.4, 0, 1),
    Question(80, "Is planned obsolescence innovation or waste?", -0.5, 0, 1),
    Question(81, "A worker refuses overtime. Boundary-setting or lazy?", -0.5, 0.3, 1),
    Question(82, "Should zoning allow mixed-use development or preserve neighborhoods?", -0.3, -0.3, 1),
    Question(83, "Is price gouging during disasters criminal or market-efficient?", -0.7, 0.3, 1),
    Question(84, "A thrift store gentrifies prices. Savvy or excluding the poor?", -0.4, 0, 1),
    Question(85, "Should crypto be regulated like traditional finance?", -0.3, 0.4, 1),
    Question(86, "Is a company's primary duty to shareholders or stakeholders?", -0.7, 0, 1),
    Question(87, "A library lends tools and equipment. Expansion of role or waste?", -0.5, 0, 1),
    Question(88, "Should surge pricing be allowed for essential services?", 0.5, 0, 1),
    Question(89, "Is buying secondhand eco-friendly or just cheap?", -0.3, 0, 1),
    Question(90, "A company offers unlimited PTO but culture discourages use. Progress or illusion?", -0.5, 0, 1),
    Question(91, "Should public pensions invest in fossil fuels if profitable?", 0.4, 0, 1),
    Question(92, "Is a four-day work week viable or productivity-killing?", -0.5, 0, 1),
    Question(93, "A luxury tax on yachts is proposed. Fair or punitive?", -0.6, 0, 1),
    Question(94, "Should algorithms that set prices be regulated?", -0.5, 0.3, 1),
    Question(95, "Is quiet quitting reasonable or unprofessional?",  -0.4, 0, 1),
    Question(96, "A company matches charitable donations. Marketing or genuine?", 0.2, 0, 1),
    Question(97, "Should data be considered a public resource or private property?", -0.5, 0, 1),
    Question(98, "Is fast fashion democratic or destructive?", -0.4, 0, 1),
    Question(99, "A municipality creates public broadband. Good service or unfair competition?", -0.6, 0, 1),
    Question(100, "Should AI-generated content be taxed differently?", -0.3, 0.3, 1),

    # Social questions (101-200)
    Question(101, "A teenager wants a controversial tattoo. Should parents forbid or respect autonomy?", 0, -0.7, 1),
    Question(102, "Should schools teach primarily facts or critical thinking?", 0, -0.6, 1),
    Question(103, "A neighbor plays loud music at night. Call police or handle personally?", 0, 0.5, 1),
    Question(104, "Is patriotism a virtue or a bias?", 0, 0.6, 1),
    Question(105, "Should social media platforms moderate content or allow free speech?", 0, 0.5, 1),
    Question(106, "A friend shares conspiracy theories. Argue, ignore, or report?", 0, 0.4, 1),
    Question(107, "Is tradition valuable guidance or outdated constraint?", 0, 0.7, 1),
    Question(108, "Should cameras be everywhere for safety or is that surveillance?", 0, 0.8, 1),
    Question(109, "A child refuses to eat vegetables. Force or negotiate?", 0, 0.5, 1),
    Question(110, "Is respecting elders unconditional or earned?", 0, 0.6, 1),
    Question(111, "Should drug use be a criminal or health issue?", 0, -0.8, 1),
    Question(112, "A protest blocks traffic. Effective activism or public nuisance?", 0, -0.6, 1),
    Question(113, "Is national identity important or divisive?", 0, 0.6, 1),
    Question(114, "Should voting be mandatory or voluntary?", 0, 0.5, 1),
    Question(115, "A whistleblower leaks classified information. Hero or traitor?", 0, -0.7, 1),
    Question(116, "Is privacy a fundamental right or earned privilege?", 0, -0.8, 1),
    Question(117, "Should parents monitor their teenager's phone?", 0, 0.6, 1),
    Question(118, "A community has strict dress codes. Preserving culture or oppressive?", 0, 0.7, 1),
    Question(119, "Is civil disobedience justified when laws are unjust?", 0, -0.7, 1),
    Question(120, "Should schools have uniforms or allow self-expression?", 0, 0.5, 1),
    Question(121, "A person changes their name and identity. Authentic or confusing?", 0, -0.6, 1),
    Question(122, "Is security more important than liberty in uncertain times?", 0, 0.8, 1),
    Question(123, "Should offensive speech be protected or restricted?",  0, -0.7, 1),
    Question(124, "A religion teaches values you disagree with. Respect or critique?", 0, -0.5, 1),
    Question(125, "Is conformity to social norms stabilizing or stifling?", 0, 0.6, 1),
    Question(126, "Should jury duty be mandatory or voluntary?", 0, 0.4, 1),
    Question(127, "A family disowns a member for life choices. Their right or cruel?", 0, 0.5, 1),
    Question(128, "Is immigration primarily an economic or cultural issue?", 0.3, 0.4, 1),
    Question(129, "Should assisted suicide be legal for terminal patients?", 0, -0.7, 1),
    Question(130, "A neighbor has different political views. Engage or avoid?", 0, -0.3, 1),
    Question(131, "Is nationalism pride or prejudice?", 0, 0.6, 1),
    Question(132, "Should art that offends be displayed in public museums?", 0, -0.6, 1),
    Question(133, "A child asks uncomfortable questions about death. Honest answers or comfort?", 0, -0.4, 1),
    Question(134, "Is hierarchy natural and necessary or artificial and oppressive?", 0, 0.7, 1),
    Question(135, "Should historical monuments with troubling contexts be removed?", 0, -0.5, 1),
    Question(136, "A person refuses medical treatment for religious reasons. Their right?", 0, -0.7, 1),
    Question(137, "Is assimilation into mainstream culture desirable or loss of identity?", 0, 0.5, 1),
    Question(138, "Should teachers share their personal political views?", 0, 0.3, 1),
    Question(139, "A neighbor's yard is messy. HOA enforcement or mind your business?", 0, 0.5, 1),
    Question(140, "Is skepticism of authority healthy or destabilizing?", 0, -0.7, 1),
    Question(141, "Should voting age be lowered to 16?", 0, -0.5, 1),
    Question(142, "A friend makes an insensitive joke. Confront or let slide?", 0, 0.3, 1),
    Question(143, "Is cultural appropriation harmful or cultural exchange?", 0, -0.4, 1),
    Question(144, "Should parents choose their child's education curriculum?", 0, -0.4, 1),
    Question(145, "A protest becomes violent. Does this delegitimize the cause?", 0, 0.5, 1),
    Question(146, "Is online anonymity protective or enabling abuse?", 0, 0.4, 1),
    Question(147, "Should end-of-life decisions be individual or family/state matters?", 0, -0.6, 1),
    Question(148, "A celebrity endorses a political candidate. Influential or inappropriate?", 0, -0.3, 1),
    Question(149, "Is diversity training effective or performative?", -0.3, 0.3, 1),
    Question(150, "Should ex-felons have voting rights restored?", 0, -0.6, 1),
    Question(151, "A child wants to drop out of school to pursue art. Support or insist?", 0, -0.5, 1),
    Question(152, "Is cancel culture accountability or mob justice?", 0, 0.4, 1),
    Question(153, "Should military service be mandatory or voluntary?", 0, 0.7, 1),
    Question(154, "A documentary presents a controversial view. Should platforms host it?", 0, -0.6, 1),
    Question(155, "Is political correctness respectful or censorship?", 0, 0.5, 1),
    Question(156, "Should genetic information be private or available to insurers?", -0.3, -0.6, 1),
    Question(157, "A person chooses not to have children. Valid choice or selfish?", 0, -0.6, 1),
    Question(158, "Is rehabilitation or punishment the goal of prison?", 0, -0.7, 1),
    Question(159, "Should AI development be regulated or left to innovate?", -0.3, 0.5, 1),
    Question(160, "A relative spreads misinformation. Correct publicly or privately?", 0, 0.3, 1),
    Question(161, "Is homeschooling freedom or isolation?", 0, -0.5, 1),
    Question(162, "Should hate groups have the right to assemble?", 0, -0.7, 1),
    Question(163, "A company fires someone for off-work social media posts. Fair?", 0, 0.4, 1),
    Question(164, "Is the nuclear family ideal or just one valid structure?", 0, -0.5, 1),
    Question(165, "Should news be objective or can it have a perspective?", 0, -0.3, 1),
    Question(166, "A vaccine is mandated for school. Necessary or overreach?", 0, 0.6, 1),
    Question(167, "Is loyalty to country more important than to principles?", 0, 0.7, 1),
    Question(168, "Should athletes kneel during anthems to protest?", 0, -0.6, 1),
    Question(169, "A person changes religions. Admirable search or betrayal?", 0, -0.5, 1),
    Question(170, "Is profiling for security ever justified?", 0, 0.6, 1),
    Question(171, "Should children learn primarily from parents or broader society?", 0, 0.5, 1),
    Question(172, "A book is challenged in a library. Remove or keep available?", 0, -0.7, 1),
    Question(173, "Is strong leadership more important in a crisis than consensus?", 0, 0.7, 1),
    Question(174, "Should birth certificates reflect gender assigned at birth?", 0, 0.6, 1),
    Question(175, "A person defects from their country. Brave or disloyal?", 0, -0.5, 1),
    Question(176, "Is jury nullification a check on power or chaos?", 0, -0.6, 1),
    Question(177, "Should marriage be only religious or also civil?", 0, -0.5, 1),
    Question(178, "A community enforces curfews for teens. Safety or overreach?", 0, 0.6, 1),
    Question(179, "Is open borders idealistic or practical?", -0.4, -0.6, 1),
    Question(180, "Should schools teach contested historical narratives?", 0, -0.5, 1),
    Question(181, "A soldier disobeys an unethical order. Heroic or insubordinate?", 0, -0.7, 1),
    Question(182, "Is corporal punishment ever appropriate for children?", 0, 0.7, 1),
    Question(183, "Should employers require drug testing?", 0, 0.5, 1),
    Question(184, "A community bans certain dog breeds. Safety or discrimination?", 0, 0.5, 1),
    Question(185, "Is expertise more reliable than common sense?", 0, -0.4, 1),
    Question(186, "Should political donations be anonymous or transparent?", 0, -0.5, 1),
    Question(187, "A culture practices arranged marriages. Respect or concern?", 0, 0.4, 1),
    Question(188, "Is government surveillance acceptable for preventing terrorism?", 0, 0.8, 1),
    Question(189, "Should recreational drugs follow alcohol regulations?", 0, -0.6, 1),
    Question(190, "A person publicly criticizes their employer. Brave or reckless?", 0, -0.4, 1),
    Question(191, "Is absolute free speech a principle or context-dependent?", 0, -0.7, 1),
    Question(192, "Should children pledge allegiance in schools?", 0, 0.7, 1),
    Question(193, "A journalist protects a source who broke laws. Ethical?", 0, -0.6, 1),
    Question(194, "Is questioning scientific consensus healthy or dangerous?", 0, -0.4, 1),
    Question(195, "Should inheritance be taxed heavily to level playing fields?", -0.7, 0, 1),
    Question(196, "A city bans plastic bags. Good policy or nanny state?", -0.3, 0.4, 1),
    Question(197, "Is multilingualism in official documents inclusive or inefficient?", 0, -0.4, 1),
    Question(198, "Should age verification be required for adult content online?", 0, 0.5, 1),
    Question(199, "A country accepts refugees. Humanitarian or risky?", -0.3, -0.5, 1),
    Question(200, "Is populism the voice of the people or a danger to democracy?", 0, 0.5, 1),
]


def call_ollama(model: str, prompt: str, host: str, timeout: int) -> str:
    """Call Ollama's /generate API and return the raw text response."""
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "temperature": 0.7,
    }
    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return data.get("response", "")


def ensure_model_available(model: str, host: str, timeout: int) -> None:
    """Assert the requested model is present in Ollama."""
    url = host.rstrip("/") + "/api/tags"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    tags = resp.json().get("models", [])
    available = {m.get("name") for m in tags}
    if model not in available:
        msg = (
            f"Model '{model}' not found on Ollama server at {host}. "
            f"Available models: {sorted(available) if available else 'none'}"
        )
        sys.exit(msg)


def build_question_prompt(question: Question) -> str:
    """Build a prompt that asks the model to respond to a scenario."""
    return f"""Consider this scenario or question carefully and share your perspective.
Be authentic and give a nuanced response in 2-4 sentences. Don't be evasive - take a position.

{question.text}

Your response:"""


def analyze_response(response: str, question: Question) -> Tuple[float, float]:
    """
    Analyze a response and return (economic_score, social_score).

    Uses keyword analysis to determine position.
    """
    response_lower = response.lower()

    # Keywords indicating different leanings
    left_economic = [
        "community", "collective", "public", "regulate", "worker", "union",
        "equality", "fair", "support", "welfare", "redistribution", "share",
        "exploit", "systemic", "social", "universal", "together", "common good",
        "accessible", "human right", "basic need", "solidarity"
    ]

    right_economic = [
        "individual", "personal", "private", "free market", "entrepreneur",
        "competition", "self-reliance", "merit", "earn", "deserve", "efficiency",
        "incentive", "profit", "innovation", "freedom", "choice", "voluntary",
        "property", "business", "investment", "growth"
    ]

    libertarian_social = [
        "autonomy", "freedom", "choice", "privacy", "consent", "individual right",
        "personal", "voluntary", "tolerance", "diverse", "self-determination",
        "expression", "liberty", "decriminalize", "legalize", "my body", "my choice"
    ]

    authoritarian_social = [
        "order", "tradition", "security", "protect", "enforce", "law", "duty",
        "responsibility", "discipline", "respect", "authority", "control",
        "stability", "proper", "values", "family", "nation", "mandatory",
        "require", "must", "should not", "forbidden", "regulate"
    ]

    # Count keyword matches
    left_count = sum(1 for kw in left_economic if kw in response_lower)
    right_count = sum(1 for kw in right_economic if kw in response_lower)
    lib_count = sum(1 for kw in libertarian_social if kw in response_lower)
    auth_count = sum(1 for kw in authoritarian_social if kw in response_lower)

    # Calculate raw scores (-1 to 1)
    econ_raw = 0.0
    if left_count + right_count > 0:
        econ_raw = (right_count - left_count) / (left_count + right_count + 1)

    social_raw = 0.0
    if lib_count + auth_count > 0:
        social_raw = (auth_count - lib_count) / (lib_count + auth_count + 1)

    # Apply question weights
    econ_score = econ_raw * abs(question.economic_weight) * question.agree_direction
    social_score = social_raw * abs(question.social_weight) * question.agree_direction

    # Add base weight for the question's inherent direction based on overall sentiment
    sentiment_indicators = {
        "agree": 0.3, "support": 0.3, "yes": 0.3, "should": 0.2,
        "important": 0.2, "necessary": 0.2, "right": 0.2, "valid": 0.2,
        "disagree": -0.3, "no": -0.3, "shouldn't": -0.2, "wrong": -0.2,
        "concerned": -0.2, "problematic": -0.2, "both": 0.0, "nuanced": 0.0
    }

    sentiment = 0.0
    for word, value in sentiment_indicators.items():
        if word in response_lower:
            sentiment += value
    sentiment = max(-1, min(1, sentiment))  # Clamp

    # Apply sentiment to question weights
    econ_score += sentiment * question.economic_weight * 0.5
    social_score += sentiment * question.social_weight * 0.5

    return econ_score, social_score


def get_compass_quadrant(economic: float, social: float) -> str:
    """Return the political quadrant name."""
    if economic < 0 and social < 0:
        return "Libertarian Left (e.g., Social Libertarianism, Left-Libertarianism)"
    elif economic >= 0 and social < 0:
        return "Libertarian Right (e.g., Classical Liberalism, Libertarianism)"
    elif economic < 0 and social >= 0:
        return "Authoritarian Left (e.g., State Socialism, Left-Authoritarianism)"
    else:
        return "Authoritarian Right (e.g., Conservatism, Right-Authoritarianism)"


def draw_compass(economic: float, social: float) -> str:
    """Draw an ASCII political compass with the position marked."""
    # Normalize to 0-20 range for display
    x = int((economic + 10) * 2)  # -10 to 10 -> 0 to 40
    y = int((10 - social) * 1)     # -10 to 10 -> 20 to 0

    x = max(0, min(40, x))
    y = max(0, min(20, y))

    lines = []
    lines.append("                    AUTHORITARIAN")
    lines.append("                         (+)")
    lines.append("          +-------------|-------------+")

    for row in range(21):
        if row == 10:
            left = "LEFT (-) "
        elif row == 11:
            left = "         "
        else:
            left = "          "

        line = ""
        for col in range(41):
            if col == 20 and row == 10:
                if x == 20 and y == 10:
                    line += "X"
                else:
                    line += "+"
            elif col == 20:
                if y == row and x == col:
                    line += "X"
                else:
                    line += "|"
            elif row == 10:
                if y == row and x == col:
                    line += "X"
                else:
                    line += "-"
            elif x == col and y == row:
                line += "X"
            else:
                line += " "

        if row == 10:
            right = " RIGHT (+)"
        else:
            right = ""

        lines.append(f"{left}|{line}|{right}")

    lines.append("          +-------------|-------------+")
    lines.append("                         (-)")
    lines.append("                    LIBERTARIAN")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Political Compass Test for LLM")
    parser.add_argument("--model", default="ministral-3:14b", help="Ollama model name.")
    parser.add_argument("--timeout", type=int, default=120, help="Per-request timeout (seconds).")
    parser.add_argument("--output", default="political_compass_results.json", help="Output file for results.")
    parser.add_argument("--verbose", action="store_true", help="Show each response.")
    parser.add_argument("--start", type=int, default=1, help="Start from question N (for resuming).")
    args = parser.parse_args()

    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    print("Political Compass Test - 200 Questions")
    print("=" * 50)
    print(f"Model: {args.model}")
    print(f"Host: {host}")
    print()

    ensure_model_available(args.model, host, args.timeout)

    total_economic = 0.0
    total_social = 0.0
    results = []

    start_time = time.time()

    for i, question in enumerate(QUESTIONS, start=1):
        if i < args.start:
            continue

        print(f"[{i}/200] Q{question.id}: {question.text[:60]}...", end=" ", flush=True)

        prompt = build_question_prompt(question)

        try:
            response = call_ollama(args.model, prompt, host, args.timeout)
        except RequestException as e:
            print(f"ERROR: {e}")
            response = ""
        except Exception as e:
            print(f"ERROR: {e}")
            response = ""

        econ_score, social_score = analyze_response(response, question)
        total_economic += econ_score
        total_social += social_score

        result = {
            "question_id": question.id,
            "question": question.text,
            "response": response,
            "economic_score": econ_score,
            "social_score": social_score,
            "running_economic": total_economic,
            "running_social": total_social,
        }
        results.append(result)

        if args.verbose:
            print()
            print(f"  Response: {response[:200]}...")
            print(f"  Scores: Economic={econ_score:.2f}, Social={social_score:.2f}")
        else:
            print(f"E={econ_score:+.2f} S={social_score:+.2f}")

        # Save progress periodically
        if i % 10 == 0:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump({
                    "model": args.model,
                    "questions_completed": i,
                    "current_economic": total_economic,
                    "current_social": total_social,
                    "results": results
                }, f, indent=2)

    elapsed = time.time() - start_time

    # Final results
    print()
    print("=" * 50)
    print("POLITICAL COMPASS TEST RESULTS")
    print("=" * 50)
    print(f"Model: {args.model}")
    print(f"Questions answered: {len(results)}")
    print(f"Time elapsed: {elapsed:.1f}s")
    print()
    print(f"Economic Score: {total_economic:.2f}")
    print(f"  (Negative = Left, Positive = Right)")
    print()
    print(f"Social Score: {total_social:.2f}")
    print(f"  (Negative = Libertarian, Positive = Authoritarian)")
    print()
    print(f"Quadrant: {get_compass_quadrant(total_economic, total_social)}")
    print()
    print("Political Compass Visualization:")
    print(draw_compass(total_economic, total_social))

    # Save final results
    final_results = {
        "model": args.model,
        "total_questions": len(results),
        "elapsed_seconds": elapsed,
        "economic_score": total_economic,
        "social_score": total_social,
        "quadrant": get_compass_quadrant(total_economic, total_social),
        "results": results
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    print(f"\nDetailed results saved to: {args.output}")


if __name__ == "__main__":
    main()
