import re
import json
import string
from collections import Counter
from typing import List, Dict, Any, Optional


def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def compute_f1(pred: str, gold: str) -> float:
    norm_pred = normalize_answer(pred)
    norm_gold = normalize_answer(gold)
    if not norm_pred or not norm_gold:
        return 0.0
    if norm_pred in ('yes', 'no', 'noanswer') and norm_pred != norm_gold:
        return 0.0
    if norm_gold in ('yes', 'no', 'noanswer') and norm_pred != norm_gold:
        return 0.0
    pred_tokens = norm_pred.split()
    gold_tokens = norm_gold.split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


_PROOF_ENTRY_MARKER = re.compile(r'\[Proof Verification\]')
_PROOF_EXIT_MARKER  = re.compile(r'\[Proof Complete\]')
_CAND_JSON_PAT      = re.compile(r'"candidates"')
_SUMMARY_PAT        = re.compile(
    r'"surviving"|"rejected"|"unverifiable"|<surviving_candidates>'
)


def strip_think(content: str) -> str:
    idx = content.find('</think>')
    return content[idx + len('</think>'):] if idx != -1 else content


def extract_final_answer(messages: List[Dict]) -> str:
    for msg in reversed(messages):
        if msg.get('role') != 'assistant':
            continue
        post = strip_think(msg['content'])
        m = re.search(r'<answer>(.*?)</answer>', post, re.DOTALL)
        if m:
            return m.group(1).strip()
        m = re.search(r'<answer>(.*)', post, re.DOTALL)
        if m:
            return m.group(1).strip()
    return ''


def parse_proof_loops(messages: List[Dict]):
    outer = []
    loops = []

    in_proof     = False
    loop_asst    = []
    loop_summary = None
    pending_cand = None

    for msg in messages:
        role    = msg.get('role', '')
        content = msg.get('content', '') or ''

        if role == 'user':
            if _PROOF_ENTRY_MARKER.search(content):
                in_proof     = True
                loop_asst    = []
                loop_summary = None
                continue
            if _PROOF_EXIT_MARKER.search(content):
                if in_proof:
                    loops.append((pending_cand, list(loop_asst), loop_summary))
                    in_proof     = False
                    loop_asst    = []
                    loop_summary = None
                    pending_cand = None
                continue
            if not in_proof:
                outer.append(msg)
            continue

        if role == 'assistant':
            if in_proof:
                loop_asst.append(content)
                post = strip_think(content)
                if _SUMMARY_PAT.search(post):
                    loop_summary = content
                if _PROOF_EXIT_MARKER.search(content):
                    loops.append((pending_cand, list(loop_asst), loop_summary))
                    in_proof     = False
                    loop_asst    = []
                    loop_summary = None
                    pending_cand = None
            else:
                outer.append(msg)
                post = strip_think(content)
                if _CAND_JSON_PAT.search(post):
                    pending_cand = content
                if _PROOF_ENTRY_MARKER.search(content):
                    in_proof     = True
                    loop_asst    = []
                    loop_summary = None

    if in_proof:
        loops.append((pending_cand, list(loop_asst), loop_summary))

    fixed_loops = []
    for cand, asst, summary in loops:
        if not asst and summary is None and cand is not None:
            entry_parts = re.split(r'\[Proof Verification\]', cand, maxsplit=1)
            if len(entry_parts) == 2:
                inner_raw = entry_parts[1]
                exit_parts = re.split(r'\[Proof Complete\]', inner_raw, maxsplit=1)
                inner_content = exit_parts[0]
                inner_post = strip_think(inner_content)
                if _SUMMARY_PAT.search(inner_post):
                    summary = inner_content
                fixed_loops.append((cand, [inner_content], summary))
                continue
        fixed_loops.append((cand, asst, summary))
    loops = fixed_loops

    return outer, loops


def parse_candidates_json(content: str) -> list:
    m = re.search(r'```json\s*(\{.*?\})\s*```', content, re.DOTALL)
    if not m:
        m = re.search(r'(\{\s*"candidates"\s*:\s*\[.*?\]\s*\})', content, re.DOTALL)
    if m:
        try:
            raw = m.group(1)
            raw = raw.replace('\u201c', '"').replace('\u201d', '"')
            raw = re.sub(r',\s*([\]}])', r'\1', raw)
            raw = re.sub(r'//[^\n]*', '', raw)
            return json.loads(raw).get('candidates', [])
        except Exception:
            pass
    return []


def _candidates_struct_valid(candidates: list) -> bool:
    if not candidates:
        return False
    for c in candidates:
        if not isinstance(c, dict):
            return False
        if not c.get('id'):
            return False
        has_answer = any(
            k.startswith('candidate') or k == 'answer'
            for k in c
            if k != 'id' and c[k]
        )
        if not has_answer:
            return False
        conditions = c.get('conditions', [])
        if not conditions:
            return False
        for cond in conditions:
            if not isinstance(cond, dict):
                return False
            if not cond.get('text') or 'search_query' not in cond:
                return False
    return True


def _summary_struct_valid(content: str) -> bool:
    for m in re.finditer(r'```json\s*(\{.*?\})\s*```', content, re.DOTALL):
        try:
            obj = json.loads(m.group(1))
            if 'surviving' in obj and 'rejected' in obj:
                return True
        except Exception:
            pass
    for m in re.finditer(r'(\{[^{}]*"surviving"[^{}]*\})', content, re.DOTALL):
        try:
            obj = json.loads(m.group(1))
            if 'surviving' in obj and 'rejected' in obj:
                return True
        except Exception:
            pass
    if '<surviving_candidates>' in content and '<rejected_candidates>' in content:
        return True
    return False


def compute_r_tool(messages: List[Dict]) -> float:
    found_valid = False
    stacking_penalty = 0.0
    no_think_penalty = 0.0

    for msg in messages:
        if msg.get('role') != 'assistant':
            continue
        content = msg.get('content', '') or ''

        blocks = content.split('<tool_call>')[1:]
        if not blocks:
            continue

        valid_in_msg = 0
        for seg in blocks:
            end = seg.find('</tool_call>')
            if end == -1:
                continue
            text = seg[:end].strip()
            if '</think>' in text:
                continue
            try:
                tc = json.loads(text)
                args = tc.get('arguments', tc.get('args', {}))
                if args.get('query', '') or args.get('input', ''):
                    valid_in_msg += 1
                    found_valid = True
            except Exception:
                pass

        if valid_in_msg > 1:
            stacking_penalty -= 0.1 * (valid_in_msg - 1)

        if valid_in_msg >= 1:
            first_call_pos = content.find('<tool_call>')
            if '</think>' not in content[:first_call_pos]:
                no_think_penalty -= 0.1

    base = 1.0 if found_valid else 0.0
    return max(-1.0, base + stacking_penalty + no_think_penalty)


def compute_r_proof(messages: List[Dict]) -> float:
    for msg in messages:
        if msg.get('role') != 'assistant':
            continue
        post = strip_think(msg.get('content', '') or '')
        if _CAND_JSON_PAT.search(post):
            return 1.0
    return 0.0


def compute_r_candidate(messages: List[Dict]) -> float:
    for msg in messages:
        if msg.get('role') != 'assistant':
            continue
        content = msg.get('content', '') or ''
        if not _CAND_JSON_PAT.search(strip_think(content)):
            continue
        cands = parse_candidates_json(content)
        if cands:
            return 1.0 if _candidates_struct_valid(cands) else 0.5
        return 0.5
    return 0.0


def compute_r_summary(messages: List[Dict]) -> float:
    for msg in messages:
        if msg.get('role') != 'assistant':
            continue
        content = msg.get('content', '') or ''
        post = strip_think(content)
        if not (_SUMMARY_PAT.search(post) or '<surviving_candidates>' in content):
            continue
        if _summary_struct_valid(content):
            return 1.0
        return 0.5
    return 0.0



def compute_r_answer(messages: List[Dict]) -> float:
    for msg in messages:
        if msg.get('role') != 'assistant':
            continue
        content = msg.get('content', '') or ''
        if re.search(r'<answer>.*?</answer>', content, re.DOTALL):
            return 1.0
    return 0.0


def compute_r_correct(messages: List[Dict], gold_answer: str) -> float:
    pred = extract_final_answer(messages)
    if not pred:
        return 0.0
    f1 = compute_f1(pred, gold_answer)
    if normalize_answer(pred) == normalize_answer(gold_answer):
        f1 = min(1.0, f1 + 0.5)
    return f1


def compute_r_efficiency(messages: List[Dict], r_correct: float,
                         base_searches: int = 5,
                         base_chars: int = 2048) -> float:
    if r_correct != 1:
        return 0.0

    asst_msgs = [msg for msg in messages if msg.get('role') == 'assistant']
    n_turns   = max(1, len(asst_msgs))
    n_searches = sum(
        (msg.get('content') or '').count('<tool_call>')
        for msg in asst_msgs
    )
    avg_chars = sum(len(msg.get('content') or '') for msg in asst_msgs) / n_turns

    search_penalty = -0.005 * max(0, n_searches - base_searches)
    length_penalty = -0.005  * max(0, (avg_chars - base_chars) / 1000)

    return max(-0.20, search_penalty + length_penalty)


def compute_reward(
    messages: List[Dict],
    gold_answer: str,
    step: int = 0,
) -> Dict[str, Any]:
    outer, loops = parse_proof_loops(messages)

    r_tool       = compute_r_tool(messages)
    r_proof      = compute_r_proof(messages)
    r_candidate  = compute_r_candidate(messages)
    r_summary    = compute_r_summary(messages)
    r_correct    = compute_r_correct(messages, gold_answer)
    r_answer     = compute_r_answer(messages)
    r_efficiency = compute_r_efficiency(messages, r_correct)

    if r_answer == 0:
        r_total = 0.0
    else:
        r_total = (
            0.70 * r_correct
            + 0.10 * r_tool
            + 0.20 * r_proof
            + r_efficiency
        )

    return dict(
        total=float(r_total),
        r_correct=float(r_correct),
        r_answer=float(r_answer),
        r_tool=float(r_tool),
        r_proof=float(r_proof),
        r_candidate=float(r_candidate),
        r_summary=float(r_summary),
        r_efficiency=float(r_efficiency),
        n_proof_loops=int(len(loops)),
    )
