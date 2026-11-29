"""Shared pieces for text-only QLoRA of the Qwen3-VL-4B language model (events JSON -> Korean commentary).

Reused from LLM/Tennis_VLM_Final/forehand_vlm.py (NF4 loader, prefix/suffix label masking, generate-with-stats)
and experiments/oracle-events-*/run_oracle.py (text-only chat template, model.visual/lm_head kept unquantized).
No downloads: local_files_only=True with a pinned revision.
"""
from __future__ import annotations
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import hashlib, json, os
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
GOLD = PROJECT / 'datasets/gold-reviewed-20261121-210646-476a91c9/tennis_commentary_reviewed.jsonl'
GOLD_SHA256 = '476a91c9edb44405590873ded2082e0a572eccb7f139475025e036d2bc33c5b1'
MODEL_ID = 'Qwen/Qwen3-VL-4B-Instruct'
REVISION = 'ebb281ec70b05090aa6165b016eac8ec08e71b17'
CACHE_DIR = (_WS + '/.cache/tennis-vlm/huggingface/hub')
FOLDS = ('match_session_M01', 'match_session_M02', 'match_session_M03', 'match_session_M04')

# LoRA only on the language model's decoder linear layers. The anchored pattern cannot match model.visual.*.
TARGET_MODULES = r'model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'
EXPECTED_TARGETS = 36 * 7

INSTRUCTION = ('주어진 테니스 포인트 이벤트만 근거로 한국어 중계 해설을 2~3문장으로 작성하세요. '
               '서브 선수, 주요 타구 흐름, 마지막 타구, 득점 선수와 포인트 종료 방식을 이벤트와 일치하게 쓰세요. '
               '선수는 화면 기준 위쪽/아래쪽으로만 부르고, 이벤트에 없는 선수 이름·점수·속도·심리·경기 상황을 추가하지 마세요. '
               '타구 수가 10구 이상일 때만 긴 랠리라고 표현하세요. 해설 문장만 출력하세요.')
# 비교 조건(기본 모델 / few-shot / LoRA) 모두 같은 생성 설정을 쓴다.
GENERATION = {'do_sample': False, 'max_new_tokens': 192, 'repetition_penalty': 1.0, 'use_cache': True}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def event_view(record):
    """모델 입력에 쓰는 이벤트만 남긴다(clip_id·세션·해설·영상 경로·source_text 제외)."""
    seq = []
    for s in record['shot_sequence']:
        item = {k: s[k] for k in ('order', 'attempt', 'player_position', 'shot', 'result') if k in s}
        seq.append(item)
    return {'server_position': record['server_position'], 'receiver_position': record['receiver_position'],
            'shot_count': record.get('shot_count'), 'shot_sequence': seq,
            'finish_type': record['finish_type'], 'point_winner': record['point_winner']}


def user_text(events):
    return INSTRUCTION + '\n\n경기 이벤트:\n' + json.dumps(events, ensure_ascii=False)


def build_messages(events, fewshot=()):
    """fewshot: [(events, commentary), ...] — 학습 세션의 실제 예시만 허용(호출부에서 검증)."""
    messages = []
    for ev, answer in fewshot:
        messages.append({'role': 'user', 'content': [{'type': 'text', 'text': user_text(ev)}]})
        messages.append({'role': 'assistant', 'content': [{'type': 'text', 'text': answer}]})
    messages.append({'role': 'user', 'content': [{'type': 'text', 'text': user_text(events)}]})
    return messages


def load_processor():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, cache_dir=CACHE_DIR, local_files_only=True,
                                         trust_remote_code=False)


def load_base(training: bool):
    import torch
    from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=['model.visual', 'lm_head'])
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=REVISION, cache_dir=CACHE_DIR, local_files_only=True, trust_remote_code=False,
        quantization_config=quant, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
    model.config.text_config.use_cache = not training
    return model


def encode_prompt(processor, messages):
    import torch
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = dict(processor.tokenizer(text, return_tensors='pt', add_special_tokens=False))
    assert not any('pixel' in k or 'video' in k or 'image' in k for k in batch), 'text-only input expected'
    return batch, text


def encode_supervised(processor, messages, answer):
    """Prompt tokens -> label -100; only the assistant answer (and its end-of-turn) is supervised."""
    import torch
    batch, prompt_text = encode_prompt(processor, messages)
    full = processor.apply_chat_template(messages + [{'role': 'assistant', 'content': [{'type': 'text', 'text': answer}]}],
                                         tokenize=False, add_generation_prompt=False)
    if not full.startswith(prompt_text):
        raise ValueError('assistant turn does not start after the generation prefix')
    suffix_ids = processor.tokenizer(full[len(prompt_text):], return_tensors='pt', add_special_tokens=False)['input_ids']
    if suffix_ids.numel() == 0:
        raise ValueError('empty answer')
    prefix = batch['input_ids']
    ids = torch.cat((prefix, suffix_ids), dim=1)
    out = {'input_ids': ids, 'attention_mask': torch.ones_like(ids),
           'labels': torch.cat((torch.full_like(prefix, -100), suffix_ids), dim=1)}
    return out, {'prompt_tokens': prefix.shape[1], 'supervised_tokens': suffix_ids.shape[1],
                 'supervised_text': full[len(prompt_text):]}


def generate(model, processor, batch, *, max_new_tokens=None):
    """Greedy generation with stop statistics (from forehand_vlm.generate)."""
    import torch
    settings = dict(GENERATION)
    if max_new_tokens is not None:
        settings['max_new_tokens'] = max_new_tokens
    with torch.inference_mode():
        ids = model.generate(**batch, **settings)
    answer_ids = ids[0, batch['input_ids'].shape[-1]:]
    answer = processor.decode(answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
    count = answer_ids.numel(); last = int(answer_ids[-1]) if count else None
    return answer.strip(), {'generated_tokens': count, 'ended_with_eos': last in eos_ids,
                            'reached_token_limit': count >= settings['max_new_tokens'], 'settings': settings}


def gpu_memory(device=0):
    import torch
    free, total = torch.cuda.mem_get_info(device)
    return {'allocated_bytes': torch.cuda.memory_allocated(device), 'reserved_bytes': torch.cuda.memory_reserved(device),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(device), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
            'device_free_bytes': free, 'device_total_bytes': total}
