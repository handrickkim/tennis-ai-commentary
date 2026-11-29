"""Descriptive checks only; no JSON parsing, no rewriting, no factual judgement."""
import re
from collections import Counter

def inspect_natural(text,stats,require_short_commentary=False):
 empty=not isinstance(text,str) or not text.strip()
 if empty:return {'empty_response':True,'repetition_candidate':False,'finish_reason':stats.get('finish_reason'),'text_form_present':False,'factual_accuracy':'not_checked_by_format_validator'}
 s=text.strip();sentences=[x.strip() for x in re.split(r'(?<=[.!?。！？])\s+|[\r\n]+',s) if x.strip()]
 normalized=[re.sub(r'\s+',' ',x).strip() for x in sentences]
 counts=Counter(normalized);words=re.findall(r'\S+',s)
 ngrams=Counter(tuple(words[i:i+4]) for i in range(max(0,len(words)-3)))
 chars=re.sub(r'\s+','',s);chargrams=Counter(chars[i:i+12] for i in range(max(0,len(chars)-11)))
 maxword=max(ngrams.values(),default=0);maxchar=max(chargrams.values(),default=0);maxsentence=max(counts.values(),default=0)
 repeat=maxword>=3 or maxchar>=4 or maxsentence>=2
 structured=s.startswith(('{','[','```json'))
 hangul=len(re.findall('[가-힣]',s))
 return {'empty_response':False,'text_form_present':hangul>0 and not structured,'looks_like_structured_output':structured,'hangul_character_count':hangul,'sentence_or_line_count_heuristic':len(sentences),'requested_2_to_3_sentences':require_short_commentary,'sentence_count_within_request':2<=len(sentences)<=3 if require_short_commentary else None,'duplicate_sentence_max':maxsentence,'word4gram_max_occurrences':maxword,'char12gram_max_occurrences':maxchar,'repeated_word4gram_candidate':' '.join(ngrams.most_common(1)[0][0]) if maxword>=3 else None,'repetition_candidate':repeat,'reached_token_limit':stats.get('reached_token_limit',False),'ended_with_eos':stats.get('ended_with_eos',False),'finish_reason':stats.get('finish_reason'),'trailing_replacement_character':s.endswith(chr(0xfffd)),'completed_nonrepetitive_short_commentary_candidate':bool(require_short_commentary and 2<=len(sentences)<=3 and stats.get('ended_with_eos') and not repeat and not structured),'factual_accuracy':'not_checked_by_format_validator','note':'Sentence and repeated n-gram measures are automatic format heuristics; human/AI reference review is separate.'}
