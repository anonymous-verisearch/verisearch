import os
os.environ["DASHSCOPE_API_KEY"] = "EMPTY"
os.environ["DASHSCOPE_API_BASE"] = "http://localhost:12345/v1"
import sys
if sys.version_info < (3, 11):
    try:
        from typing_extensions import Self
        import typing
        typing.Self = Self
    except ImportError:
        raise ImportError("pip install typing_extensions")
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
import operator
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, ToolMessage, AIMessage
from langchain_qwq import ChatQwQ
from search_tool import SearchResults
from prompt import main_reasoning_prompt, prompt_0_reasoning, prompt_1_candidate_generation, prompt_2_proof_execution, prompt_react, prompt_reflection_reasoning, prompt_reflection_reflect
from langgraph.prebuilt import create_react_agent
from langchain_core.runnables import RunnableConfig
from config import Configuration
import random
import json
import pickle
import time
from datetime import datetime
import re
import string

tool = SearchResults(max_results=5)

def _replace_condition_queue(left: list, right: list) -> list:
    return right

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    condition_queue: Annotated[list, _replace_condition_queue]


class Agent:

    def __init__(self, model, tools, search_cache=None, mode='proof',
                 max_outer_searches=5, max_inner_searches=3):
        self.mode = mode
        self.max_outer_searches = max_outer_searches
        self.max_inner_searches = max_inner_searches
        graph = StateGraph(AgentState)
        
        if mode == 'reflection':
            graph.add_node("reasoning", self.reasoning_reflection)
            graph.add_node("reflect", self.reflect)
            graph.add_node("search", self.search_basic)

            graph.set_entry_point("reasoning")

            graph.add_edge("reasoning", "reflect")
            graph.add_conditional_edges(
                "reflect",
                self.reflect_router,
                {"search": "search", "end": END}
            )
            graph.add_edge("search", "reasoning")

        elif mode == 'react':
            _react_prompt = prompt_react()
            try:
                self.graph = create_react_agent(model, tools, prompt=_react_prompt)
            except TypeError:
                self.graph = create_react_agent(model, tools, messages_modifier=_react_prompt)
            self.tools = {t.name: t for t in tools}
            self.model = model.bind_tools(tools)
            self.base_model = model
            self.search_cache = search_cache if search_cache is not None else {}
            self.cache_hits = 0
            self.cache_misses = 0
            return

        elif mode in ('basic', 'prompt'):
            graph.add_node("reasoning", self.reasoning_basic)
            graph.add_node("search", self.search_basic)
            
            graph.set_entry_point("reasoning")
            
            graph.add_conditional_edges(
                "reasoning",
                self.reasoning_basic_router,
                {"search": "search", "end": END}
            )
            graph.add_edge("search", "reasoning")
            
        else:
            graph.add_node("reasoning_0", self.reasoning_0)
            graph.add_node("search_outer", self.search_outer)
            graph.add_node("reasoning_1", self.reasoning_1)
            graph.add_node("proof_loop", self.proof_loop)
            graph.add_node("reasoning_2", self.reasoning_2)
            graph.add_node("search_inner", self.search_inner)
            graph.add_node("end_proof", self.end_proof)
            
            graph.set_entry_point("reasoning_0")
            
            graph.add_conditional_edges(
                "reasoning_0",
                self.reasoning_0_router,
                {"search": "search_outer", "end": END}
            )
            
            graph.add_edge("search_outer", "reasoning_1")
            
            graph.add_conditional_edges(
                "reasoning_1",
                self.reasoning_1_router,
                {"search": "search_outer", "proof": "proof_loop"}
            )
            
            graph.add_conditional_edges(
                "proof_loop",
                self.proof_loop_router,
                {"reasoning_2": "reasoning_2", "end_proof": "end_proof"}
            )
            
            graph.add_edge("search_inner", "reasoning_2")
            
            graph.add_conditional_edges(
                "reasoning_2",
                self.reasoning_2_router,
                {"search": "search_inner", "summary": "proof_loop", "force_end": "end_proof"}
            )
            
            graph.add_edge("end_proof", "reasoning_0")
        
        self.graph = graph.compile()
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)
        self.base_model = model
        self.search_cache = search_cache if search_cache is not None else {}
        self.cache_hits = 0
        self.cache_misses = 0
    
    def extract_doc_ids(self, evidence_text: str) -> set:
        pattern = r'<evidence id="([^"]+)">'
        return set(re.findall(pattern, evidence_text))
    
    def count_outer_searches(self, state: AgentState) -> int:
        count = 0
        in_proof = False
        for msg in state['messages']:
            if isinstance(msg, SystemMessage) and "[Proof Loop Start]" in msg.content:
                in_proof = True
            elif isinstance(msg, SystemMessage) and "[Proof Loop End]" in msg.content:
                in_proof = False
            elif isinstance(msg, ToolMessage) and not in_proof:
                count += 1
        return count
    
    def count_inner_searches(self, state: AgentState) -> int:
        count = 0
        for msg in reversed(state['messages']):
            if isinstance(msg, SystemMessage) and "[Proof Loop End]" in msg.content:
                return 0
            if isinstance(msg, SystemMessage) and "[Proof Loop Start]" in msg.content:
                return count
            if isinstance(msg, ToolMessage):
                count += 1
        return 0
    

    def _split_proof_loops(self, messages: list) -> tuple:
        outer_messages = []
        proof_loop_blocks = []
        
        in_proof = False
        current_loop_msgs = []
        current_summary = None
        
        cand_gen_indices = {}
        for i, msg in enumerate(messages):
            if isinstance(msg, SystemMessage) and "[Candidate Generation]" in msg.content:
                if i + 1 < len(messages) and isinstance(messages[i + 1], AIMessage):
                    cand_gen_indices[i + 1] = True
        
        pending_cand_gen = None
        
        for i, msg in enumerate(messages):
            if isinstance(msg, SystemMessage) and "[Candidate Generation]" in msg.content:
                continue 
            
            if i in cand_gen_indices:
                pending_cand_gen = msg
                outer_messages.append(msg)
                continue
            
            if isinstance(msg, SystemMessage) and "[Proof Loop Start]" in msg.content:
                in_proof = True
                current_loop_msgs = []
                current_summary = None
                continue
            
            if isinstance(msg, SystemMessage) and "[Proof Loop End]" in msg.content:
                in_proof = False
                proof_loop_blocks.append((pending_cand_gen, current_loop_msgs, current_summary))
                pending_cand_gen = None
                current_loop_msgs = []
                current_summary = None
                continue
            
            if in_proof:
                if isinstance(msg, SystemMessage):
                    continue
                if isinstance(msg, AIMessage) and (
                    "<surviving_candidates>" in msg.content or "<rejected_candidates>" in msg.content
                ):
                    current_summary = msg
                    current_loop_msgs.append(msg)
                else:
                    current_loop_msgs.append(msg)
            else:
                outer_messages.append(msg)
        
        if in_proof:
            proof_loop_blocks.append((pending_cand_gen, current_loop_msgs, current_summary))
        
        return outer_messages, proof_loop_blocks

    def reasoning_0(self, state: AgentState):
        messages = state['messages']
        
        original_question = ""
        for msg in messages:
            if isinstance(msg, HumanMessage):
                original_question = msg.content
                break
        
        prompt_text = prompt_0_reasoning(original_question)
        
        outer_messages, proof_loop_blocks = self._split_proof_loops(messages)
        
        filtered_messages = list(outer_messages)
        if filtered_messages and isinstance(filtered_messages[0], HumanMessage):
            filtered_messages[0] = HumanMessage(content=prompt_text)
        
        for loop_idx, (cand_gen, loop_msgs, summary) in enumerate(proof_loop_blocks):
            header = SystemMessage(content=f"[Past Proof Loop {loop_idx + 1} — full detail below]")
            filtered_messages.append(header)
            if cand_gen:
                filtered_messages.append(SystemMessage(
                    content=f"[Proof Loop {loop_idx + 1} Candidates]\n{cand_gen.content}"
                ))
            for m in loop_msgs:
                filtered_messages.append(m)
        
        outer_budget_exhausted = self.count_outer_searches(state) >= self.max_outer_searches
        message = self.model.invoke(filtered_messages)
        
        has_tool_calls = hasattr(message, 'tool_calls') and len(message.tool_calls) > 0
        has_answer = "<answer>" in message.content
        _usage_meta = message.usage_metadata or {}
        _resp_meta = message.response_metadata.get("token_usage") or {}
        output_tokens = (
            _usage_meta.get("output_tokens")
            or _resp_meta.get("completion_tokens")
            or 0
        )
        is_truncated = (not has_tool_calls and not has_answer and output_tokens >= 4096)
        
        if is_truncated:
            filtered_messages.append(message)
            filtered_messages.append(HumanMessage(
                content="Your previous response was cut off. Please issue a search tool call now, or output your final answer in <answer>...</answer> tags."
            ))
            message = self.model.invoke(filtered_messages)
            has_tool_calls = hasattr(message, 'tool_calls') and len(message.tool_calls) > 0
            has_answer = "<answer>" in message.content
        
        if outer_budget_exhausted and has_tool_calls and not has_answer:
            filtered_messages.append(message)
            filtered_messages.append(HumanMessage(
                content="Search budget exhausted. You cannot issue more searches. Based on all available evidence above, output your best final answer now using: <answer>your answer</answer>"
            ))
            message = self.base_model.invoke(filtered_messages)
            if "<answer>" not in message.content:
                filtered_messages.append(message)
                filtered_messages.append(HumanMessage(
                    content="CRITICAL: You MUST output an answer now. Output 'unresolved' when the answer is unknown. Do NOT output candidates JSON. Do NOT issue searches. Output format: <answer>your best answer based on evidence</answer>"
                ))
                message = self.base_model.invoke(filtered_messages)
            if hasattr(message, 'tool_calls'):
                message.tool_calls = []
        
        return {"messages": [message]}
    
    def reasoning_1(self, state: AgentState):
        messages = state['messages']
        
        original_question = ""
        for msg in messages:
            if isinstance(msg, HumanMessage):
                original_question = msg.content
                break
        
        prompt_text = prompt_1_candidate_generation(original_question)
        
        outer_messages, proof_loop_blocks = self._split_proof_loops(messages)
        
        filtered_messages = list(outer_messages)
        
        for loop_idx, (cand_gen, loop_msgs, summary) in enumerate(proof_loop_blocks):
            header = SystemMessage(content=f"[Past Proof Loop {loop_idx + 1} — full detail below]")
            filtered_messages.append(header)
            if cand_gen:
                filtered_messages.append(SystemMessage(
                    content=f"[Proof Loop {loop_idx + 1} Candidates]\n{cand_gen.content}"
                ))
            for m in loop_msgs:
                filtered_messages.append(m)
        
        filtered_messages.append(HumanMessage(content=prompt_text))
        
        message = self.model.invoke(filtered_messages)
        
        has_candidates = bool(re.search(r'"candidates"\s*:', message.content))
        has_tool_calls = hasattr(message, 'tool_calls') and len(message.tool_calls) > 0
        
        if not has_candidates and not has_tool_calls:
            filtered_messages.append(message)
            filtered_messages.append(HumanMessage(
                content="You must choose an action NOW: either issue a search tool call, or output candidates JSON to enter Proof Loop. Do not output plain reasoning text."
            ))
            message = self.model.invoke(filtered_messages)
            has_candidates = bool(re.search(r'"candidates"\s*:', message.content))
            has_tool_calls = hasattr(message, 'tool_calls') and len(message.tool_calls) > 0
        
        if has_candidates and not has_tool_calls:
            condition_queue = self._build_condition_queue(message.content)
            marker = SystemMessage(content="[Candidate Generation]")
            return {"messages": [marker, message], "condition_queue": condition_queue}
        else:
            return {"messages": [message]}
    
    def reasoning_2(self, state: AgentState):
        messages = state['messages']
        condition_queue = list(state.get('condition_queue', []))
        
        prompt_text = prompt_2_proof_execution(condition_queue=condition_queue if condition_queue else None,
                                               max_inner_searches=self.max_inner_searches)
        
        outer_messages, proof_loop_blocks = self._split_proof_loops(messages)
        
        wrapped_outer = []
        for m in outer_messages:
            if isinstance(m, ToolMessage):
                wrapped_outer.append(SystemMessage(
                    content=f"[Outer Search Result — context only, CANNOT be used for verification]\n{m.content}"
                ))
            else:
                wrapped_outer.append(m)
        input_messages = wrapped_outer
        
        if proof_loop_blocks:
            past_loops = proof_loop_blocks[:-1]
            current_loop_tuple = proof_loop_blocks[-1]
        else:
            past_loops = []
            current_loop_tuple = None
        
        for loop_idx, (cand_gen, loop_msgs, summary) in enumerate(past_loops):
            input_messages.append(SystemMessage(
                content=f"[Past Proof Loop {loop_idx + 1} — historical, for reference]"
            ))
            if cand_gen:
                input_messages.append(SystemMessage(
                    content=f"[Proof Loop {loop_idx + 1} Candidates]\n{cand_gen.content}"
                ))
            for m in loop_msgs:
                input_messages.append(m)
        
        current_loop_label = len(past_loops) + 1
        if current_loop_tuple is not None:
            cand_gen, loop_msgs, summary = current_loop_tuple
            input_messages.append(SystemMessage(
                content=f"[Current Proof Loop {current_loop_label} — ongoing verification]"
            ))
            if cand_gen:
                input_messages.append(SystemMessage(
                    content=f"[Candidates to Verify]\n{cand_gen.content}"
                ))
            for m in loop_msgs:
                input_messages.append(m)
        
        input_messages.append(HumanMessage(content=prompt_text))
        
        message = self.model.invoke(input_messages)
        
        has_tool_calls = hasattr(message, 'tool_calls') and len(message.tool_calls) > 0
        has_summary = "<surviving_candidates>" in message.content or "<rejected_candidates>" in message.content
        
        if not has_tool_calls and not has_summary:
            input_messages.append(message)
            input_messages.append(HumanMessage(
                content="You MUST pick exactly one action: (1) issue ONE inner search tool call, OR (2) output the final summary with <surviving_candidates> and <rejected_candidates> tags. No other output is allowed."
            ))
            message = self.model.invoke(input_messages)
            has_tool_calls = hasattr(message, 'tool_calls') and len(message.tool_calls) > 0
            has_summary = "<surviving_candidates>" in message.content or "<rejected_candidates>" in message.content
            
            if not has_tool_calls and not has_summary:
                raise ValueError(
                    f"Reasoning_2 produced invalid output after retry. "
                    f"Expected tool_call or summary, got: {message.content[:200]}"
                )
        
        return {"messages": [message]}
    
    def _build_condition_queue(self, content: str, top_k: int = 2) -> list:
        queue = []
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', content, re.DOTALL)
        if not json_match:
            json_match = re.search(r'(\{\s*"candidates"\s*:\s*\[.*?\]\s*\})', content, re.DOTALL)
        if json_match:
            try:
                raw = json_match.group(1)
                raw = raw.replace('\u201c', '"').replace('\u201d', '"').replace('\u2018', "'").replace('\u2019', "'")
                raw = re.sub(r',\s*([\]}])', r'\1', raw)
                raw = re.sub(r'//[^\n]*', '', raw)
                data = json.loads(raw)
                for candidate in data.get('candidates', []):
                    cid = candidate.get('id', '')
                    raw_conds = candidate.get('conditions', [])
                    parsed = []
                    for cond in raw_conds:
                        if isinstance(cond, dict):
                            parsed.append({
                                'candidate_id': cid,
                                'condition': cond.get('text', str(cond)),
                                'search_query': cond.get('search_query', ''),
                                'status': 'pending'
                            })
                        else:
                            parsed.append({'candidate_id': cid, 'condition': str(cond), 'search_query': '', 'status': 'pending'})
                    queue.extend(parsed[:top_k])
                if queue:
                    return queue
            except Exception:
                pass
        
        for m in re.finditer(r'(C\d+)[^:]*:\s*conditions?\s*[:\-]?\s*([^\n]+(?:\n(?!C\d).*)*)', content, re.IGNORECASE):
            cid = m.group(1)
            cond_text = m.group(2).strip()
            cand_conds = []
            for line in cond_text.split('\n'):
                line = re.sub(r'^[-*\d\.]+\s*', '', line.strip())
                if line:
                    cand_conds.append({'candidate_id': cid, 'condition': line, 'search_query': '', 'status': 'pending'})
            queue.extend(cand_conds[:top_k])
        
        return queue

    def _prune_rejected_from_queue(self, queue: list, last_r2_content: str) -> list:
        rejected_ids = set(re.findall(r'<rejected_candidates>.*?</rejected_candidates>', last_r2_content, re.DOTALL))
        rejected_block = re.search(r'<rejected_candidates>(.*?)</rejected_candidates>', last_r2_content, re.DOTALL)
        if rejected_block:
            rejected_ids = set(re.findall(r'\b(C\d+)\b', rejected_block.group(1)))
        
        json_match = re.search(r'\{\s*"surviving".*?\}', last_r2_content, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(0))
                rejected_ids.update(data.get('rejected', []))
            except Exception:
                pass
        
        if not rejected_ids:
            return queue
        
        pruned = [item for item in queue if item.get('candidate_id') not in rejected_ids]
        return pruned

    def search_outer(self, state: AgentState, max_retries=3, retry_delay=2):
        return self._execute_search(state, max_retries, retry_delay, is_outer=True)
    
    def search_inner(self, state: AgentState, max_retries=3, retry_delay=2):
        return self._execute_search(state, max_retries, retry_delay, is_outer=False)
    
    def _execute_search(self, state: AgentState, max_retries=3, retry_delay=2, is_outer=True):
        messages = state['messages']
        
        tool_calls = []
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and hasattr(msg, 'tool_calls') and msg.tool_calls:
                tool_calls = msg.tool_calls
                break
        
        if not is_outer and len(tool_calls) > 1:
            tool_calls = tool_calls[:1]

        results = []
        for t in tool_calls:
            if not isinstance(t.get('args'), dict) or not t.get('args'):
                result = "Invalid tool call arguments, please retry with valid query"
                results.append(ToolMessage(tool_call_id=t['id'], name=t.get('name', 'unknown'), content=str(result)))
                continue
            
            if t['name'] not in self.tools:
                result = "bad tool name, retry"
            else:
                args = t['args']
                if isinstance(args, dict) and 'arguments' in args:
                    args = args['arguments']
                
                query_str = args.get('query', '') if isinstance(args, dict) else str(args)
                
                if not query_str or not query_str.strip():
                    raise ValueError(
                        f"Empty search query detected. The model must provide a non-empty query string."
                    )
                
                result = None
                last_error = None
                for attempt in range(max_retries):
                    try:
                        result = self.tools[t['name']].invoke(args)
                        if isinstance(result, str) and ("timeout" in result.lower() or "timed out" in result.lower()):
                            last_error = result
                            if attempt < max_retries - 1:
                                time.sleep(retry_delay)
                                continue
                        break
                    except Exception as e:
                        last_error = str(e)
                        if attempt < max_retries - 1:
                            time.sleep(retry_delay)
                
                if result is None or (isinstance(result, str) and ("timeout" in result.lower() or "timed out" in result.lower())):
                    result = f"Search failed after {max_retries} attempts due to timeout or error. Please try a different query or skip this search."
            
            results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))
        
        if not results:
            raise ValueError(
                "Search node called with no valid tool_calls. "
                "The model must issue a non-empty search query before calling search."
            )
        
        return {"messages": results}
    
    def proof_loop(self, state: AgentState):
        messages = state['messages']
        
        in_proof = False
        for msg in reversed(messages):
            if isinstance(msg, SystemMessage) and "[Proof Loop End]" in msg.content:
                break
            if isinstance(msg, SystemMessage) and "[Proof Loop Start]" in msg.content:
                in_proof = True
                break
        
        if not in_proof:
            marker = SystemMessage(content="[Proof Loop Start]")
            return {"messages": [marker]}
        else:
            return {"messages": []}
    
    def end_proof(self, state: AgentState):
        end_marker = SystemMessage(content="[Proof Loop End]")
        return {"messages": [end_marker]}
    

    def reasoning_reflection(self, state: AgentState):
        messages = state['messages']

        reflect_system = SystemMessage(content=prompt_reflection_reasoning(
            self._get_original_query(messages)
        ))
        input_messages = [reflect_system] + [
            m for m in messages if not isinstance(m, SystemMessage)
        ]
        message = self.base_model.invoke(input_messages)
        return {"messages": [message]}

    def reflect(self, state: AgentState):
        messages = state['messages']

        outer_budget_exhausted = self.count_outer_searches(state) >= self.max_outer_searches

        reflect_system = SystemMessage(content=prompt_reflection_reflect())
        input_messages = [reflect_system] + [
            m for m in messages if not isinstance(m, SystemMessage)
        ]

        if outer_budget_exhausted:
            input_messages.append(HumanMessage(
                content="Search budget exhausted. You cannot issue any more searches. "
                        "Based on all available evidence above, output your best final answer: "
                        "<answer>your answer</answer>"
            ))
            message = self.base_model.invoke(input_messages)
        else:
            message = self.model.invoke(input_messages)

        return {"messages": [message]}

    def reflect_router(self, state: AgentState):
        result = state['messages'][-1]
        if hasattr(result, 'tool_calls') and len(result.tool_calls) > 0:
            return "search"
        return "end"

    def _get_original_query(self, messages: list) -> str:
        for m in messages:
            if isinstance(m, HumanMessage):
                return m.content
        return ""

    def reasoning_basic(self, state: AgentState):
        messages = state['messages']
        message = self.model.invoke(messages)
        return {"messages": [message]}
    
    def search_basic(self, state: AgentState, max_retries=3, retry_delay=2):
        return self._execute_search(state, max_retries, retry_delay, is_outer=True)
    
    def reasoning_basic_router(self, state: AgentState):
        result = state['messages'][-1]
        
        if hasattr(result, 'tool_calls') and len(result.tool_calls) > 0:
            return "search"
        else:
            return "end"
    
    def reasoning_1_router(self, state: AgentState):
        result = state['messages'][-1]
        messages = state['messages']
        
        if len(messages) >= 2 and isinstance(messages[-2], SystemMessage) and "[Candidate Generation]" in messages[-2].content:
            return "proof"
        if isinstance(result, AIMessage) and '"candidates"' in result.content:
            return "proof"
        
        outer_count = self.count_outer_searches(state)
        if outer_count >= self.max_outer_searches:
            return "proof"
        
        if hasattr(result, 'tool_calls') and len(result.tool_calls) > 0:
            return "search"
        
        return "proof"
    
    def reasoning_0_router(self, state: AgentState):
        result = state['messages'][-1]
        
        outer_count = self.count_outer_searches(state)
        if outer_count >= self.max_outer_searches:
            return "end"
        
        if hasattr(result, 'tool_calls') and len(result.tool_calls) > 0:
            return "search"
        else:
            return "end"
    
    def _parse_surviving_ids(self, content: str) -> list:
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', content, re.DOTALL)
        if not json_match:
            json_match = re.search(r'\{\s*"surviving"\s*:\s*\[.*?\].*?\}', content, re.DOTALL)
        if json_match:
            try:
                raw = json_match.group(1) if '```' in json_match.group(0) else json_match.group(0)
                raw = raw.replace('\u201c', '"').replace('\u201d', '"').replace('\u2018', "'").replace('\u2019', "'")
                raw = re.sub(r',\s*([\]}])', r'\1', raw)
                raw = re.sub(r'//[^\n]*', '', raw)
                data = json.loads(raw)
                return data.get('surviving', [])
            except Exception:
                pass
        
        surviving_match = re.search(r'<surviving_candidates>(.*?)</surviving_candidates>', content, re.DOTALL)
        if surviving_match:
            surviving_text = surviving_match.group(1).strip()
            if not surviving_text:
                return []
            ids = re.findall(r'\bC\d+\b', surviving_text)
            if ids:
                return ids
            lines = [l.strip() for l in surviving_text.split('\n') if l.strip()]
            return [f'C{i+1}' for i in range(len(lines))]
        return []

    def proof_loop_router(self, state: AgentState):
        messages = state['messages']
        
        last_ai = None
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                last_ai = msg
                break
        
        if last_ai is None:
            return "reasoning_2"
        
        if "<surviving_candidates>" in last_ai.content or "<rejected_candidates>" in last_ai.content:
            surviving_ids = self._parse_surviving_ids(last_ai.content)
            return "end_proof"
        
        return "reasoning_2"
    
    def reasoning_2_router(self, state: AgentState):
        result = state['messages'][-1]
        
        inner_count = self.count_inner_searches(state)
        if inner_count >= self.max_inner_searches:
            return "force_end"
        
        has_tool_calls = hasattr(result, 'tool_calls') and len(result.tool_calls) > 0
        has_summary = "<surviving_candidates>" in result.content or "<rejected_candidates>" in result.content
        
        if has_tool_calls:
            return "search"
        elif has_summary:
            return "summary"
        else:
            raise ValueError(
                f"Reasoning_2 router: invalid output — no tool_call and no summary. "
                f"Content: {result.content[:200]}"
            )


openai_api_key = "EMPTY"
openai_api_base = "http://localhost:12345/v1"

model = ChatQwQ(
    model="Qwen/QwQ-32B",
    temperature=0.0,
    seed=42,
    max_tokens=4096
)
