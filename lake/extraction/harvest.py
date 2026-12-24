"""Check the contents of a proposed evaluation case against the text the writer saw."""
from __future__ import annotations

import re


def check_candidates(items: list, shown: dict[str, str]) -> list[str]:
    """Called after the runner checks the list, citation objects and reference syntax."""
    problems = []
    if len(items) > 4:
        problems.append('harvest allows at most four candidates')
    ids = set()
    for number, item in enumerate(items, 1):
        label = f'candidate {number}'
        name = item.get('id')
        if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9]*(?:_[a-z0-9]+)*', name):
            problems.append(f'{label} needs a snake_case id')
        elif name in ids:
            problems.append(f'{label} repeats an id')
        else:
            ids.add(name)
        if item.get('family') not in ('bug_repair', 'binary_container', 'x86_re', 'rubric_case'):
            problems.append(f'{label} needs a known family')
        for key in ('failure_trigger', 'fixture'):
            if not isinstance(item.get(key), str) or not item[key].strip():
                problems.append(f'{label} needs a nonempty {key}')
        check = item.get('check')
        if not isinstance(check, dict) or not all(
            isinstance(check.get(k), str) and check[k].strip() for k in ('pass', 'fail')
        ):
            problems.append(f'{label} needs both pass and fail checks')
        elif check['pass'].strip() == check['fail'].strip():
            problems.append(f'{label} has identical pass and fail checks')

        roles = set()
        excerpts = {}
        for position, citation in enumerate(item['citations'], 1):
            ref = citation['ref']
            role = citation.get('shows')
            if role in ('failure', 'correct behavior'):
                roles.add(role)
            else:
                problems.append(f'{label} citation {position} needs a valid shows field')
            quote = citation.get('quote')
            if (not isinstance(quote, str) or sum(c.isalnum() for c in quote) < 2 or len(quote.split()) > 25
                    or '[' in quote or ']' in quote or quote not in shown.get(ref, '')):
                problems.append(f'{label} citation {position} needs an exact quote from the displayed turn '
                                '(at least two letters or digits, at most 25 words)')
            elif excerpts.setdefault((ref, quote.strip()), role) != role:
                problems.append(f'{label} cannot use the same quote from one turn for both roles')
        if len(roles) != 2:
            problems.append(f'{label} needs evidence of both failure and correct behavior')
    return problems
