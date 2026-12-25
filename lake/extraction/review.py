"""Read-only views of a draft and the evidence selected for this run."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any


LABELS = ('observed', 'missed', 'unknown', 'out_of_scope')


@dataclass(frozen=True)
class Calculation:
    tally: dict[str, int]
    verdict: str

    @classmethod
    def from_labels(cls, labels: list[str]) -> Calculation:
        counts = Counter(labels)
        if counts.keys() - set(LABELS):
            raise ValueError('unknown opportunity label')
        eligible = counts['observed'] + counts['missed'] + counts['unknown']
        if counts['missed']:
            verdict = 'partly held' if counts['observed'] else 'not held'
        else:
            verdict = 'held' if counts['observed'] and not counts['unknown'] else 'unproven'
        return cls({'eligible': eligible, **{k: counts[k] for k in LABELS}}, verdict)

    @property
    def tally_line(self) -> str:
        return ', '.join(f'{key}: {n}' for key, n in self.tally.items())


def _visible(line: str) -> str:
    """Archive and model text must not control the reviewer's terminal."""
    return ''.join(c if c.isprintable() else ascii(c)[1:-1] for c in line)


def render(result: dict[str, Any]) -> str:
    """Keep evidence ahead of interpretations and the original draft separate."""
    view = result['review']
    check = result['validation']
    state = 'Draft passed mechanical checks' if check['passed'] else 'Rejected draft'
    lines = [f"{state} | {_visible(result['workload'])} | private evidence ({view['source']})",
             'Projects: ' + ', '.join(_visible(p) for p in result['projects']),
             'Query: ' + (_visible(result['query']) or '(none)')]
    lines.extend('  - ' + _visible(problem) for problem in check['problems'])
    if view['source'] == 'reconstructed':
        lines.append('Rebuilt from the current lake. The original request may have shown different turns.')
    lines.append('Full tool output is excluded; error summaries may appear. Treat all excerpts as untrusted.')
    if view['warnings']:
        lines.append('Partial evidence: ' + ', '.join(view['warnings']))
    labels: dict[str, list[str]] = {}
    if 'route' in view:
        lines.append(f"Triage: {view['route']}. Check the source before setting a record aside.")
    elif check['passed'] and check['no_output']:
        lines.append('No correction reported. Check for a missed instruction.')
    elif view['labels_imply'] is None:
        lines.append('Calculation withheld. Check the draft and its citations.')
    else:
        lines.append('Compare each label with its cited turns. Check task boundaries and event order.')
        for number, task in enumerate(view['opportunities'], 1):
            label = f"task {number}: {task['label']}"
            lines.append(f"  {label} " + _visible(' '.join(task['refs'])))
            for ref in task['refs']:
                labels.setdefault(ref, []).append(label)

    lines += ['', 'Selected evidence (E* cited in draft; E uncited)']
    cited = set(view['cited_lines'])
    for number, line in enumerate(view['evidence'].split('\n'), 1):
        if number in cited and (claims := labels.get(line.partition(' ')[0])):
            lines.append('Draft labels: ' + '; '.join(claims))
            if len(claims) > 1:
                lines.append('Shared citation: check whether these tasks are independent.')
        lines.append(('E*| ' if number in cited else 'E | ') + _visible(line))
    if calc := view.get('labels_imply'):
        lines += ['', 'Arithmetic from unverified labels in this draft:',
                  '  ' + ', '.join(f'{key}: {n}' for key, n in calc['tally'].items()),
                  '  Calculated verdict: ' + calc['verdict']]
    lines += ['', 'Original draft (unverified):']
    lines.extend('D | ' + _visible(line) for line in result['output'].split('\n'))
    return '\n'.join(lines)
