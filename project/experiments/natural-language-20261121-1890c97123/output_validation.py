"""Read-only validation fixes: never salvage nested JSON or fill model content."""
import json,re

def parse_root(text):
 if not isinstance(text,str) or not text.strip():return None,'empty_raw_response'
 s=text.strip()
 if s.startswith('```'):
  s=re.sub(r'^```(?:json)?\s*','',s,count=1,flags=re.I)
  s=re.sub(r'\s*```$','',s,count=1)
 start=s.find('{')
 if start<0:return None,'no_json_object'
 try:
  value,end=json.JSONDecoder().raw_decode(s[start:])
 except json.JSONDecodeError as error:return None,'incomplete_or_invalid_root_json: '+str(error)
 if not isinstance(value,dict):return None,'root_not_object'
 if s[start+end:].strip():return None,'trailing_non_json_content'
 return value,None

def validate_output(text,kind):
 raw_ok=isinstance(text,str) and bool(text.strip())
 if kind=='natural_language':return {'raw_nonempty':raw_ok,'parse_success':None,'schema_valid':None,'content_valid':raw_ok,'status':'content_present' if raw_ok else 'empty_response'}
 value,error=parse_root(text)
 required={'stage1':{'server_position','observed_shots','last_shot','finish_type','point_winner','uncertainty'},'stage2':{'point_winner','finish_type','observed_shots','result_evidence','commentary','uncertain'},'caption':{'commentary'}}[kind]
 missing=sorted(required-set(value)) if value is not None else sorted(required)
 issues=[]
 if value is not None:
  if 'observed_shots' in required and not isinstance(value.get('observed_shots'),list):issues.append('observed_shots_not_list')
  if 'commentary' in required:
   if not isinstance(value.get('commentary'),str):issues.append('commentary_not_string')
   elif not value['commentary'].strip():issues.append('empty_commentary')
 schema_ok=value is not None and not missing
 content_ok=schema_ok and not issues
 return {'raw_nonempty':raw_ok,'parse_success':value is not None,'parse_error':error,'parsed':value,'missing_keys':missing,'content_issues':issues,'schema_valid':schema_ok,'content_valid':content_ok,'status':'parse_failed' if value is None else ('schema_failed' if not schema_ok else ('content_failed' if not content_ok else 'format_and_content_present')),'semantic_correctness':'not_determined_by_parser'}
