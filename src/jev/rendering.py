# Prompt rendering for Open-Jev rows -> PGuard marker text.
#
# Two probe designs share the same state/question rendering:
#   slot:   one marker after the full option list; kind-specific heads
#           predict the option slot index (full context at readout).
#   option: one marker right after each option text; a shared binary head
#           scores every option at its own position (PGuard multi-marker).

import json

KIND2ID = {'choice': 0, 'noul': 1, 'score': 2}
ID2KIND = {v: k for k, v in KIND2ID.items()}
MAX_OPTIONS = 16
# OOD split contains score scales up to 8 points (train max 5); slots 6-8
# receive no training supervision and test zero-shot slot generalization.
SCORE_MAX_OPTIONS = 8


def render_state(state_json):
    obj = json.loads(state_json)
    if isinstance(obj, str):
        return obj
    return json.dumps(obj, ensure_ascii=False, indent=1)


def render_content(state_text, question, options, design):
    if design == 'slot':
        option_lines = [f'{i + 1}. {opt}' for i, opt in enumerate(options)]
        body = '\n'.join(option_lines)
        return f'{state_text}\n\nQuestion: {question}\n\nOptions:\n{body}\n\nAnswer:<MARKER###1>'
    if design == 'option':
        option_lines = [f'{i + 1}. {opt}<MARKER###{i + 1}>' for i, opt in enumerate(options)]
        body = '\n'.join(option_lines)
        return f'{state_text}\n\nQuestion: {question}\n\nOptions:\n{body}'
    raise ValueError(design)


def strip_markers(text):
    import re
    return re.sub(r'<MARKER###(\d+)>', '', text)