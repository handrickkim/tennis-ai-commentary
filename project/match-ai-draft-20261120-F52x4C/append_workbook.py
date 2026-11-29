"""Append AI sheets, retaining all original worksheet/style/link XML bytes."""
from pathlib import Path
import zipfile,xml.etree.ElementTree as ET,hashlib,json
from xml.sax.saxutils import escape
from urllib.parse import quote,unquote
S='http://schemas.openxmlformats.org/spreadsheetml/2006/main';R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
def col(i):
 s=''
 while i:i,k=divmod(i-1,26);s=chr(65+k)+s
 return s
def sheet_xml(rows):
 fields=list(rows[0]);end=col(len(fields))+str(len(rows)+1);x=f'<worksheet xmlns="{S}" xmlns:r="{R}"><dimension ref="A1:{end}"/><sheetViews><sheetView workbookViewId="0"><pane xSplit="1" ySplit="1" topLeftCell="B2" state="frozen"/></sheetView></sheetViews><cols>'
 for i,key in enumerate(fields,1):
  width=18 if i==1 or key in ['split','상태','구간수','입력프레임수'] else (52 if any(v in key for v in ['샷','이동','결과','정보','권고','시점','한계','원문','필요','상황']) else 30);x+=f'<col min="{i}" max="{i}" width="{width}" customWidth="1"/>'
 x+='</cols><sheetData>';links=[]
 for ri,values in enumerate([fields]+[[r[k] for k in fields] for r in rows],1):
  x+=f'<row r="{ri}" ht="120" customHeight="1">'
  for ci,v in enumerate(values,1):
   cell=col(ci)+str(ri);style=1 if ri==1 else 2
   if ri>1 and fields[ci-1] in ['AI입력프레임_링크','모델원문_링크'] and v:
    links.append((cell,str(v)));v='실제 입력 프레임 열기' if fields[ci-1]=='AI입력프레임_링크' else '모델 원문 열기';style=3
   if isinstance(v,(int,float)) and not isinstance(v,bool):x+=f'<c r="{cell}" s="{style}" t="n"><v>{v}</v></c>'
   else:
    v=str(v);assert len(v)<=32767,'Excel cell too long';x+=f'<c r="{cell}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(v)}</t></is></c>'
  x+='</row>'
 x+=f'</sheetData><autoFilter ref="A1:{end}"/>'
 if links:x+='<hyperlinks>'+''.join(f'<hyperlink ref="{cell}" r:id="rId{i}"/>' for i,(cell,_) in enumerate(links,1))+'</hyperlinks>'
 x+='</worksheet>';rels='<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(f'<Relationship Id="rId{i}" Type="{R}/hyperlink" Target="{escape(quote(path,safe="/._-"))}" TargetMode="External"/>' for i,(_,path) in enumerate(links,1))+'</Relationships>'
 return x.encode(),rels.encode() if links else None

def append_sheets(source,target,new_sheets):
 with zipfile.ZipFile(source) as z:parts={n:z.read(n) for n in z.namelist()}
 wb=ET.fromstring(parts['xl/workbook.xml']);sheets=wb.find(f'{{{S}}}sheets');existing_names=[s.attrib['name'] for s in sheets];assert not set(existing_names)&{name for name,_ in new_sheets};next_id=max(int(s.attrib['sheetId']) for s in sheets)+1
 additions=[];rel_add=[];type_add=[]
 for k,(name,rows) in enumerate(new_sheets,next_id):
  rid='rIdAI'+str(k);assert rid.encode() not in parts['xl/_rels/workbook.xml.rels'];p=f'xl/worksheets/sheet{k}.xml';assert p not in parts;xml,rels=sheet_xml(rows);parts[p]=xml
  if rels:parts[f'xl/worksheets/_rels/sheet{k}.xml.rels']=rels
  additions.append(f'<sheet name="{escape(name)}" sheetId="{k}" r:id="{rid}"/>');rel_add.append(f'<Relationship Id="{rid}" Type="{R}/worksheet" Target="worksheets/sheet{k}.xml"/>');type_add.append(f'<Override PartName="/{p}" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
 for name,ending,insert in [('xl/workbook.xml','</sheets>',''.join(additions)),('xl/_rels/workbook.xml.rels','</Relationships>',''.join(rel_add)),('[Content_Types].xml','</Types>',''.join(type_add))]:
  data=parts[name].decode('utf-8');assert data.count(ending)==1;parts[name]=data.replace(ending,insert+ending).encode('utf-8')
 with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
  for name,data in parts.items():z.writestr(name,data)
 changed_metadata={'xl/workbook.xml','xl/_rels/workbook.xml.rels','[Content_Types].xml'};checks={}
 with zipfile.ZipFile(source) as old,zipfile.ZipFile(target) as new:
  assert new.testzip() is None
  for name in old.namelist():
   if name not in changed_metadata:checks[name]=old.read(name)==new.read(name)
  assert all(checks.values())
  for name in new.namelist():
   if name.endswith(('.xml','.rels')):ET.fromstring(new.read(name))
  for name in new.namelist():
   if name.endswith('.rels') and 'worksheets' in name:
    for link in ET.fromstring(new.read(name)):
     if link.attrib.get('TargetMode')=='External':assert (Path(target).parent/unquote(link.attrib['Target'])).is_file(),link.attrib['Target']
 return dict(original_sheet_names=existing_names,new_sheet_names=[name for name,_ in new_sheets],original_parts_preserved_byte_for_byte=checks,all_original_worksheets_and_hyperlinks_unchanged=True,new_external_links_verified=True)
