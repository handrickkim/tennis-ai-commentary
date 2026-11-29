"""Small OOXML writer for this review packet; no packages or macros required."""
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZIP_DEFLATED

def col(index):
    result=""
    while index:
        index,rem=divmod(index-1,26);result=chr(65+rem)+result
    return result

def attr(value):
    return escape(str(value),{'"':"&quot;"})

def create_workbook(path,sheets):
    main="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg="http://schemas.openxmlformats.org/package/2006/relationships"
    parts={}
    content=['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
      '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
      '<Default Extension="xml" ContentType="application/xml"/>',
      '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
      '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>']
    wb=[f'<workbook xmlns="{main}" xmlns:r="{rel}"><bookViews><workbookView/></bookViews><sheets>']
    wb_rels=[f'<Relationships xmlns="{pkg}">']
    for number,spec in enumerate(sheets,1):
        name=spec["name"]; rows=spec["rows"]; widths=spec.get("widths",[18]*len(rows[0]))
        assert len(name)<=31 and all(len(row)==len(rows[0]) for row in rows)
        content.append(f'<Override PartName="/xl/worksheets/sheet{number}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
        wb.append(f'<sheet name="{attr(name)}" sheetId="{number}" r:id="rId{number}"/>')
        wb_rels.append(f'<Relationship Id="rId{number}" Type="{rel}/worksheet" Target="worksheets/sheet{number}.xml"/>')
        ncols=len(rows[0]);nrows=len(rows);links=[]
        split=spec.get("freeze_cols",0)
        pane=f'<pane xSplit="{split}" ySplit="1" topLeftCell="{col(split+1)}2" activePane="{"bottomRight" if split else "bottomLeft"}" state="frozen"/>'
        xml=[f'<worksheet xmlns="{main}" xmlns:r="{rel}"><dimension ref="A1:{col(ncols)}{nrows}"/>',
          '<sheetViews><sheetView workbookViewId="0">'+pane+'</sheetView></sheetViews>',
          '<sheetFormatPr defaultRowHeight="18"/><cols>']
        for index,width in enumerate(widths,1):
            xml.append(f'<col min="{index}" max="{index}" width="{width}" customWidth="1"/>')
        xml.append('</cols><sheetData>')
        for rownum,row in enumerate(rows,1):
            height=30 if rownum==1 else spec.get("row_height",64)
            xml.append(f'<row r="{rownum}" ht="{height}" customHeight="1">')
            for index,value in enumerate(row,1):
                ref=col(index)+str(rownum)
                style=1 if rownum==1 else (2 if index in spec.get("editable_cols",()) else 0)
                if isinstance(value,dict) and "formula" in value:
                    xml.append(f'<c r="{ref}" s="5" t="str"><f>{escape(value["formula"])}</f><v>{escape(value.get("value",""))}</v></c>')
                elif isinstance(value,dict) and "link" in value:
                    links.append((ref,value["link"]))
                    xml.append(f'<c r="{ref}" s="4" t="inlineStr"><is><t xml:space="preserve">{escape(value["text"])}</t></is></c>')
                elif isinstance(value,(int,float)) and not isinstance(value,bool):
                    xml.append(f'<c r="{ref}" s="{style}"><v>{value}</v></c>')
                else:
                    val="" if value is None else str(value)
                    xml.append(f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(val)}</t></is></c>')
            xml.append('</row>')
        xml.append('</sheetData>')
        if spec.get("filter",True):
            xml.append(f'<autoFilter ref="A1:{col(ncols)}{nrows}"/>')
        validations=spec.get("validations",[])
        if validations:
            xml.append(f'<dataValidations count="{len(validations)}">')
            for validation in validations:
                typ=validation.get("type","list")
                extra=' operator="between"' if typ=="decimal" else ""
                xml.append(f'<dataValidation type="{typ}"{extra} sqref="{attr(validation["range"])}" allowBlank="1" showErrorMessage="1" errorStyle="stop" showInputMessage="1" promptTitle="검수 입력" prompt="목록에서 선택하거나 지정 범위에 입력하세요." errorTitle="입력값 확인" error="지정한 선택지 또는 숫자 범위를 사용하세요.">')
                if typ=="list": formula='"'+",".join(validation["values"])+'"'
                else:formula=str(validation["min"])
                xml.append("<formula1>"+escape(formula)+"</formula1>")
                if typ=="decimal":xml.append("<formula2>"+escape(str(validation["max"]))+"</formula2>")
                xml.append("</dataValidation>")
            xml.append("</dataValidations>")
        if links:
            xml.append("<hyperlinks>")
            relationships=[f'<Relationships xmlns="{pkg}">']
            for index,(ref,target) in enumerate(links,1):
                xml.append(f'<hyperlink ref="{ref}" r:id="rId{index}"/>')
                relationships.append(f'<Relationship Id="rId{index}" Type="{rel}/hyperlink" Target="{attr(target)}" TargetMode="External"/>')
            xml.append("</hyperlinks>");relationships.append("</Relationships>")
            parts[f"xl/worksheets/_rels/sheet{number}.xml.rels"]="".join(relationships)
        xml.append('<pageMargins left="0.25" right="0.25" top="0.5" bottom="0.5" header="0.2" footer="0.2"/></worksheet>')
        parts[f"xl/worksheets/sheet{number}.xml"]="".join(xml)
    wb.append(f'</sheets><calcPr calcId="191029" calcMode="auto" fullCalcOnLoad="1"/></workbook>')
    wb_rels.append(f'<Relationship Id="rId{len(sheets)+1}" Type="{rel}/styles" Target="styles.xml"/></Relationships>')
    content.append("</Types>")
    parts["[Content_Types].xml"]="".join(content)
    parts["_rels/.rels"]=f'<Relationships xmlns="{pkg}"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>'
    parts["xl/workbook.xml"]="".join(wb);parts["xl/_rels/workbook.xml.rels"]="".join(wb_rels)
    parts["xl/styles.xml"]='''<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
    <fonts count="3"><font><sz val="10"/><name val="Malgun Gothic"/></font><font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="Malgun Gothic"/></font><font><sz val="10"/><color rgb="FF0563C1"/><u/><name val="Malgun Gothic"/></font></fonts>
    <fills count="5"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF244670"/><bgColor indexed="64"/></patternFill></fill><fill><patternFill patternType="solid"><fgColor rgb="FFFFF2CC"/><bgColor indexed="64"/></patternFill></fill><fill><patternFill patternType="solid"><fgColor rgb="FFF2F2F2"/><bgColor indexed="64"/></patternFill></fill></fills>
    <borders count="2"><border/><border><left style="thin"><color rgb="FFD9E1F2"/></left><right style="thin"><color rgb="FFD9E1F2"/></right><top style="thin"><color rgb="FFD9E1F2"/></top><bottom style="thin"><color rgb="FFD9E1F2"/></bottom></border></borders>
    <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
    <cellXfs count="6"><xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf><xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf><xf numFmtId="0" fontId="0" fillId="3" borderId="1" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf><xf numFmtId="0" fontId="0" fillId="4" borderId="1" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf><xf numFmtId="0" fontId="2" fillId="0" borderId="1" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf><xf numFmtId="0" fontId="0" fillId="4" borderId="1" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'''
    with ZipFile(path,"x",compression=ZIP_DEFLATED) as z:
        for name,content in parts.items():
            z.writestr(name,'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'+content if not content.startswith("<?xml") else content)

