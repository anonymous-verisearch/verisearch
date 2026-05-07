import json
import os
import re
import sys
from typing import Dict, List, Optional

import requests

_this_dir = os.path.dirname(os.path.abspath(__file__))
_v2_dir   = os.path.join(_this_dir, '..', '..', 'RL_v2.0', 'code')
for _p in [_this_dir, _v2_dir]:
    if os.path.exists(os.path.join(_p, 'reward_fn.py')):
        sys.path.insert(0, _p)
        break

from reward_fn import (
    compute_reward,
    extract_final_answer,
    strip_think,
    parse_proof_loops,
)

from swift.rewards import ORM, orms
from swift.rollout.multi_turn import MultiTurnScheduler, multi_turns


class ProofLoopScheduler(MultiTurnScheduler):
    SEARCH_API_URL = os.getenv("SEARCH_API_URL", "http://127.0.0.1:1234/search")
    SEARCH_TOPK    = int(os.getenv("SEARCH_TOPK", "5"))

    _CAND_JSON_PAT = re.compile(r'"candidates"')
    _SUMMARY_PAT   = re.compile(
        r'"surviving"|"rejected"|"unverifiable"|<surviving_candidates>'
    )

    def check_finished(
        self,
        infer_request,
        response_choice,
        current_turn: int,
    ) -> bool:
        try:
            if super().check_finished(infer_request, response_choice, current_turn):
                return True
            content = response_choice.message.content or ''
            post = strip_think(content)
            if bool(re.search(r'<answer>', post)):
                return True
            has_tool_call  = bool(re.search(r'<tool_call>', content))
            has_candidates = bool(self._CAND_JSON_PAT.search(post))
            has_summary    = bool(self._SUMMARY_PAT.search(post))
            if has_summary:
                prior = ''.join(
                    str(m.get('content', '') or '')
                    for m in infer_request.messages
                    if m.get('role') == 'assistant'
                )
                if self._SUMMARY_PAT.search(prior):
                    return True
            if not any([has_tool_call, has_candidates, has_summary]):
                return True
            return False
        except Exception:
            return True


    def step(
        self,
        infer_request,
        response_choice,
        current_turn: int,
    ) -> Dict:
        try:
            return self._step_impl(infer_request, response_choice, current_turn)
        except Exception as e:
            raw_ids   = getattr(response_choice, 'token_ids', None) or []
            token_ids = list(raw_ids)
            loss_mask = [1] * len(token_ids)
            return {
                "infer_request":      infer_request,
                "response_token_ids": token_ids,
                "response_loss_mask": loss_mask,
                "rollout_infos":      {"event": f"step_error: {e}", "turn": current_turn},
            }

    def _step_impl(
        self,
        infer_request,
        response_choice,
        current_turn: int,
    ) -> Dict:
        content   = response_choice.message.content or ''
        raw_ids   = getattr(response_choice, 'token_ids', None) or []
        token_ids = list(raw_ids)
        loss_mask = [1] * len(token_ids)
        post      = strip_think(content)

        def _add_tool_response(tool_content: str):
            infer_request.messages.append({"role": "tool_response", "content": tool_content})
            rendered = (
                f'<|im_end|>\n<|im_start|>user\n'
                f'<tool_response>\n{tool_content}\n</tool_response>'
                f'<|im_end|>\n'
            )
            env_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            token_ids.extend(env_ids)
            loss_mask.extend([0] * len(env_ids))

        queries = []
        for seg in content.split('<tool_call>')[1:]:
            end = seg.find('</tool_call>')
            text = seg[:end].strip() if end != -1 else seg.strip()
            try:
                tc = json.loads(text)
                args_ = tc.get('arguments', tc.get('args', {}))
                q = args_.get('query', '') or args_.get('input', '')
                if q:
                    queries.append(q)
            except Exception:
                pass

        if self._CAND_JSON_PAT.search(post):
            if queries:
                query        = queries[0]
                tool_content = self._search(query)
                _add_tool_response(tool_content)
                return {
                    "infer_request":      infer_request,
                    "response_token_ids": token_ids,
                    "response_loss_mask": loss_mask,
                    "rollout_infos":      {"event": "proof_loop+search", "query": query, "turn": current_turn},
                }
            return {
                "infer_request":      infer_request,
                "response_token_ids": token_ids,
                "response_loss_mask": loss_mask,
                "rollout_infos":      {"event": "proof_loop_start", "turn": current_turn},
            }

        if queries:
            query        = queries[0]
            tool_content = self._search(query)
            _add_tool_response(tool_content)
            return {
                "infer_request":      infer_request,
                "response_token_ids": token_ids,
                "response_loss_mask": loss_mask,
                "rollout_infos":      {"query": query, "turn": current_turn, "result_len": len(tool_content)},
            }

        if self._SUMMARY_PAT.search(post):
            return {
                "infer_request":      infer_request,
                "response_token_ids": token_ids,
                "response_loss_mask": loss_mask,
                "rollout_infos":      {"event": "proof_loop_end", "turn": current_turn},
            }

        return {
            "infer_request":      infer_request,
            "response_token_ids": token_ids,
            "response_loss_mask": loss_mask,
            "rollout_infos":      {"event": "no_recognized_output", "turn": current_turn},
        }

    def _search(self, query: str) -> str:
        MAX_DOC_CHARS = 800
        for attempt, (top_n, timeout) in enumerate(
            [(self.SEARCH_TOPK, 30), (max(1, self.SEARCH_TOPK // 2), 20)], start=1
        ):
            try:
                resp = requests.post(
                    self.SEARCH_API_URL,
                    json={"query": query, "top_n": top_n},
                    timeout=timeout,
                )
                resp.raise_for_status()
                docs = resp.json()

                if isinstance(docs, dict):
                    docs = docs.get("results", [])

                if not docs:
                    return "<evidence>\nNo results found.\n</evidence>"

                parts = []
                for doc in docs:
                    doc_id   = doc.get("id", "unknown")
                    contents = doc.get("contents", doc.get("text", ""))
                    if len(contents) > MAX_DOC_CHARS:
                        contents = contents[:MAX_DOC_CHARS] + "..."
                    parts.append(f'<evidence id="{doc_id}">\n{contents}\n</evidence>')

                return "\n".join(parts)

            except requests.Timeout:
                if attempt == 2:
                    return "<evidence>\nSearch timeout after retry. Please try a different query.\n</evidence>"
            except Exception as e:
                return f"<evidence>\nSearch error: {e}\n</evidence>"


class ProofRewardORM(ORM):
    def __call__(
        self,
        completions: List[str],
        answer: List[str],
        **kwargs,
    ) -> List[float]:
        trainer_state = kwargs.get("trainer_state", None)
        global_step   = trainer_state.global_step if trainer_state is not None else 0

        all_messages: Optional[List] = kwargs.get('messages', None)

        trajectory_inputs: Optional[Dict] = kwargs.get("trajectory_inputs", None)
        request_ids: Optional[List[str]]  = kwargs.get("request_id", None)

        rewards: List[float] = []

        for i, (completion, gold) in enumerate(zip(completions, answer)):
            messages = None

            if all_messages is not None and i < len(all_messages):
                candidate = all_messages[i]
                if isinstance(candidate, list) and len(candidate) > 1:
                    messages = candidate

            if messages is None and trajectory_inputs is not None and request_ids is not None:
                rid = request_ids[i] if i < len(request_ids) else None
                if rid is not None:
                    trajectory_items = trajectory_inputs.get(rid)
                    if trajectory_items:
                        messages = trajectory_items[-1].get('messages', None)

            if messages is None:
                messages = [{"role": "assistant", "content": completion}]

            try:
                result = compute_reward(messages, gold, step=global_step)
                rewards.append(result["total"])
            except Exception:
                rewards.append(0.0)

        return rewards


multi_turns["proof_loop_scheduler"] = ProofLoopScheduler
orms["proof_reward"]                = ProofRewardORM
