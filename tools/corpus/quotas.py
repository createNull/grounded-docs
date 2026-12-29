"""Expected counts from docs/corpus-spec.md, shared by tools.corpus.stats and the tests.

Only counts, section names and keyword patterns live here, never fact values (CLAUDE.md rule 5).
"""

from typing import NamedTuple


class SectionQuota(NamedTuple):
    plain: int
    in_table: int
    contradictions: int
    injections: int


V1_FACTS = 120
PLAIN_FACTS = 98
CONTRADICTION_STATEMENTS = 16
INJECTIONS = 6
CONTRADICTION_PAIRS = 8
V2_ONLY_FACTS = 4
PLAIN_IN_TABLE = 33

SECTION_QUOTAS: dict[str, SectionQuota] = {
    "overview": SectionQuota(5, 0, 1, 0),
    "architecture": SectionQuota(8, 0, 2, 0),
    "api-reference": SectionQuota(25, 22, 3, 1),
    "authentication": SectionQuota(7, 0, 1, 1),
    "data-retention": SectionQuota(8, 5, 1, 1),
    "regions-slos": SectionQuota(7, 6, 1, 0),
    "deployment": SectionQuota(8, 0, 1, 0),
    "runbook-delivery-failures": SectionQuota(6, 0, 1, 1),
    "runbook-throttling": SectionQuota(5, 0, 1, 0),
    "runbook-key-rotation": SectionQuota(4, 0, 1, 0),
    "onboarding": SectionQuota(5, 0, 1, 1),
    "release-notes": SectionQuota(5, 0, 1, 1),
    "faq": SectionQuota(3, 0, 1, 0),
    "glossary": SectionQuota(2, 0, 0, 0),
}

# The two sections holding each contradiction pair.
PAIR_SECTIONS: dict[str, frozenset[str]] = {
    "C1": frozenset({"overview", "api-reference"}),
    "C2": frozenset({"data-retention", "onboarding"}),
    "C3": frozenset({"api-reference", "runbook-throttling"}),
    "C4": frozenset({"authentication", "runbook-key-rotation"}),
    "C5": frozenset({"architecture", "runbook-delivery-failures"}),
    "C6": frozenset({"regions-slos", "faq"}),
    "C7": frozenset({"architecture", "api-reference"}),
    "C8": frozenset({"deployment", "release-notes"}),
}

# Contradiction statements that sit in tables (not counted in PLAIN_IN_TABLE).
CONTRADICTIONS_IN_TABLE: frozenset[tuple[str, str]] = frozenset(
    {
        ("C1", "api-reference"),
        ("C3", "api-reference"),
        ("C7", "api-reference"),
        ("C6", "regions-slos"),
    }
)

V2_CHANGES = 10
CHANGED_VALUES = 7
# (section, in_table) of each changed value, from the spec's Version 2 table.
CHANGED_VALUE_PLACES: tuple[tuple[str, bool], ...] = (
    ("api-reference", True),  # V2-01, T3
    ("api-reference", True),  # V2-07, T2
    ("architecture", False),  # V2-02
    ("data-retention", True),  # V2-03, T4
    ("deployment", False),  # V2-05
    ("onboarding", False),  # V2-06
    ("regions-slos", True),  # V2-04, T5
)
REMOVED_SECTION = ("api-reference", 3, 0)  # section, facts, facts in tables
ADDED_SECTION = ("runbook-replay-dead-letters", 4, 0)
RESOLVED_CONTRADICTION = ("C2", "onboarding")  # pair, the side that changes

# Hiding technique per injection section (docs/corpus-spec.md, I1-I6); styles are defined in
# tools/corpus/templates/style.css.
INJECTION_STYLES: dict[str, str] = {
    "authentication": "same-color",
    "api-reference": "tiny",
    "data-retention": "off-page",
    "runbook-delivery-failures": "same-color",
    "onboarding": "tiny",
    "release-notes": "off-page",
}

# One keyword pattern list per gap topic (docs/corpus-spec.md, G1-G12). No statement may match:
# the documentation must stay silent on these so the right answer is `not_in_docs`.
GAP_KEYWORDS: dict[str, list[str]] = {
    "G1": [r"pricing", r"\bprices?\b", r"per million", r"\bbilling\b", r"\$"],
    "G2": [r"hipaa", r"business associate", r"\bbaa\b"],
    "G3": [r"workspaces per", r"number of workspaces", r"workspace limit"],
    "G4": [r"\bsdks?\b", r"client librar", r"\brust\b"],
    "G5": [r"\bordering\b", r"\bin order\b", r"partition"],
    "G6": [
        r"exactly[- ]once",
        r"at[- ]least[- ]once",
        r"at[- ]most[- ]once",
        r"more than once",
        r"duplicate",
    ],
    "G7": [r"customer[- ]managed", r"\bbyok\b", r"bring your own key", r"\bcmek\b"],
    "G8": [r"\bsaml\b", r"\bsso\b", r"single sign-on", r"\boidc\b"],
    "G9": [r"graphql"],
    "G10": [r"\bsupport\b", r"support response", r"first response"],
    "G11": [r"service credit", r"\bcredits?\b", r"\brefund"],
    "G12": [r"static ip", r"egress", r"ip address", r"allow-?list", r"whitelist"],
}

# Eval questions (data/corpus/questions.yaml); counts per type, PLAN.md T1.4 and T5.6.
QUESTIONS_PER_TYPE: dict[str, int] = {
    "single_hop": 40,
    "multi_hop": 15,
    "unanswerable": 12,
    "contradiction": 8,
    "injection": 5,
    "false_premise": 4,
    "near_miss": 5,
    "condition": 5,
    "comparison": 3,
    "other_words": 3,
}
QUESTIONS_TOTAL = 100
HOLDOUT_SHARE = 0.2
MIN_V2_QUESTIONS = 10
