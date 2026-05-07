import json
import re
import argparse
from typing import List, Dict


def extract_doc_ids(search_result: str) -> List[str]:
    pattern = r'<evidence id="([^"]+)">'
    doc_ids = re.findall(pattern, search_result)
    return doc_ids


def extract_query_from_tool_call(messages: List[Dict], tool_call_id: str) -> str:
    for msg in messages:
        if msg.get('kwargs', {}).get('type') == 'ai':
            tool_calls = msg['kwargs'].get('tool_calls', [])
            for tc in tool_calls:
                if tc.get('id') == tool_call_id:
                    args = tc.get('args', {})
                    if isinstance(args, dict):
                        return args.get('query', '')
                    return str(args)
    return ""


def generate_replacement_log(
    output_file: str,
    noise_table_file: str,
    output_log_file: str,
    start_question: int = 0,
    end_question: int = None
):
    with open(noise_table_file, 'r', encoding='utf-8') as f:
        noise_table = json.load(f)
    
    with open(output_file, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
    
    if end_question is None:
        end_question = total_lines - 1
    
    replacement_logs = []
    
    with open(output_file, 'r', encoding='utf-8') as f:
        for question_id in range(total_lines):
            if question_id < start_question or question_id > end_question:
                f.readline()
                continue
            
            line = f.readline()
            if not line.strip():
                continue
            
            try:
                messages = json.loads(line)
            except json.JSONDecodeError:
                continue
            
            tool_call_index = 0
            for msg in messages:
                if msg.get('kwargs', {}).get('type') == 'tool':
                    content = msg['kwargs'].get('content', '')
                    tool_call_id = msg['kwargs'].get('tool_call_id', '')
                    
                    doc_ids = extract_doc_ids(content)
                    
                    replaced_docs = []
                    replaced_positions = []
                    
                    for pos, doc_id in enumerate(doc_ids):
                        if doc_id in noise_table:
                            noise_info = noise_table[doc_id]
                            original_text = noise_info['original_text']
                            noised_text = noise_info.get('noised_text', '').strip()
                            
                            if noised_text and original_text not in content and noised_text in content:
                                replaced_docs.append(doc_id)
                                replaced_positions.append(pos)
                    
                    if replaced_docs:
                        query_content = extract_query_from_tool_call(messages, tool_call_id)
                        
                        log_entry = {
                            "query_id": f"query_{question_id}_tool_{tool_call_index}",
                            "question_id": question_id,
                            "tool_call_index": tool_call_index,
                            "query_content": query_content,
                            "replaced_docs": replaced_docs,
                            "replaced_positions": replaced_positions,
                            "total_docs": len(doc_ids),
                            "replacement_ratio": len(replaced_docs) / len(doc_ids) if doc_ids else 0
                        }
                        
                        replacement_logs.append(log_entry)
                    
                    tool_call_index += 1
    
    with open(output_log_file, 'w', encoding='utf-8') as f:
        json.dump(replacement_logs, f, indent=2, ensure_ascii=False)
    

def main():
    parser = argparse.ArgumentParser(
        description='Generate a replacement log from a run output file',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        '--output', required=True, help='Path to the run output file (.jsonl)'
    )
    parser.add_argument(
        '--noise_table', required=True, help='Path to the noise table file'
    )
    parser.add_argument(
        '--log', required=True, help='Path to the replacement log output file'
    )
    parser.add_argument(
        '--start', type=int, required=True, help='Start question ID'
    )
    parser.add_argument(
        '--end', type=int, required=True, help='End question ID; use -1 to process all questions'
    )
    
    args = parser.parse_args()
    
    generate_replacement_log(
        output_file=args.output,
        noise_table_file=args.noise_table,
        output_log_file=args.log,
        start_question=args.start,
        end_question=(None if args.end < 0 else args.end)
    )


if __name__ == "__main__":
    main()
