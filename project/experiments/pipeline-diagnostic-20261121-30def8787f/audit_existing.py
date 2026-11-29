from pathlib import Path
from collections import Counter
import hashlib,json,sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from output_validation import parse_root,validate_output
plan=json.loads((R/'diagnostic-plan.json').read_text());recent=Path(plan['recent']);base=Path(plan['baseline']);first=Path(plan['first_baseline'])
def readl(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def write(p,x):
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
rows=[];summary={}
for name,path,kind in [('initial_baseline',first/'baseline/predictions.jsonl','stage2'),('A_baseline',base/'A_uniform/predictions.jsonl','stage2'),('stage1',recent/'stage1/predictions.jsonl','stage1'),('stage2',recent/'stage2/predictions.jsonl','stage2')]:
 records=readl(path);counts=Counter();problems=[]
 for r in records:
  raw=r.get('output','');checked=validate_output(raw,kind);strict=checked.get('parsed');stored=r.get('parsed_output');stats=r.get('generation_stats',{})
  text_file=path.parent/(r['clip_id']+'.txt')
  raw_file_matches=(text_file.read_text()==raw+'\n') if text_file.exists() else None
  same=stored==strict
  counts['records']+=1;counts['raw_empty']+=not bool(raw.strip());counts['parse_failed']+=not checked['parse_success'];counts['schema_failed']+=checked['parse_success'] and not checked['schema_valid'];counts['content_failed']+=checked['schema_valid'] and not checked['content_valid'];counts['raw_commentary_empty']+=strict is not None and strict.get('commentary')=='';counts['stored_parse_differs_strict']+=not same;counts['eos']+=bool(stats.get('ended_with_eos'));counts['token_limit']+=bool(stats.get('reached_token_limit'));counts['status_success_despite_invalid_output']+=r['status']=='success' and not checked['content_valid']
  if not same:problems.append({'clip_id':r['clip_id'],'stored_parsed_keys':sorted(stored) if isinstance(stored,dict) else None,'strict_error':checked['parse_error'],'stored_parse_error':r.get('parse_error')})
  rows.append({'source':name,'clip_id':r['clip_id'],'raw_output':raw,'stored_parsed':stored,'validation':checked,'stored_parse_matches_strict':same,'raw_txt_matches_record':raw_file_matches,'generation_stats':stats,'input_tokens':r.get('input_tokens'),'raw_commentary_missing_or_empty':strict is None or not strict.get('commentary')})
 summary[name]={'counts':dict(counts),'parser_disagreements':problems,'generated_token_range':[min(r['generation_stats']['generated_tokens'] for r in records),max(r['generation_stats']['generated_tokens'] for r in records)],'last_token_counts':dict(Counter(r['generation_stats']['last_token_id'] for r in records))}
with (R/'raw_parse_schema_audit.jsonl').open('x') as f:
 for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
summary['stage2_direct_cause']={'raw_json_already_contains_empty_commentary':summary['stage2']['counts']['raw_commentary_empty']==18,'parsing_did_not_remove_commentary':all(r['stored_parse_matches_strict'] for r in rows if r['source']=='stage2'),'raw_whole_response_empty':summary['stage2']['counts']['raw_empty'],'source_response_nonempty_but_commentary_empty':18,'EOS_all18':summary['stage2']['counts']['eos']==18,'max_tokens_not_reached_all18':summary['stage2']['counts']['token_limit']==0,'deep_model_reason_not_proven':'A output-conditioned test needed; weak observation and schema/default bias are hypotheses.'}
summary['prompt_issues']={'hard_logical_impossibility':False,'constraint_tension':['2-4 sentences requested while source has no recognized shots/results and additions forbidden','uncertain field offers a separate place for prose; commentary template has empty string, allowing uncertain-only model answers','outcome audit fields are defined by commentary while commentary is supposed to derive from those facts; extra self-consistency burden','schema is shown as an example object without constrained decoding or required-key enforcement at generation time'],'status_bug':'status=success only checks nonempty overall response, so empty commentary/missing fields were runtime success; no semantic success validation in old runner'}
write(R/'cpu_existing_analysis.json',summary)
# Regressions use actual old outputs, not invented test strings only.
old_invalid=[r for r in rows if r['source']=='initial_baseline' and not r['validation']['parse_success']]
assert len(old_invalid)==4 and all(r['stored_parsed'] is not None for r in old_invalid)
assert all(parse_root(r['raw_output'])[0] is None for r in old_invalid)
s2=[r for r in rows if r['source']=='stage2'];assert len(s2)==18 and all(r['validation']['status']=='schema_failed' for r in s2)
assert all(r['validation']['parsed']['commentary']=='' for r in s2)
write(R/'validation_regression.json',{'old_truncated_nested_objects_rejected':len(old_invalid),'empty_caption_schema_failure_detected':18,'raw_records_unchanged':True,'tests_passed':True})
print(json.dumps(summary,ensure_ascii=False,indent=2))
