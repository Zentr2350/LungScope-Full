"""Compare the filled specification to the retained original template and its rendered insertion."""
from pathlib import Path
from zipfile import ZipFile
import argparse,hashlib,json,re
from docx import Document
from docx.oxml.ns import qn
from lxml import etree
import pypdfium2 as pdfium
from PIL import ImageChops

ROOT=Path(__file__).resolve().parents[1];D=ROOT/'docs'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def text(d):return '\n'.join(p.text for p in d.paragraphs)
def check(word_render):
    ref=D/'templates/Шаблон_ТЗ_2025_точная_копия.docx'
    final=D/'ТЗ_Самохвалов.docx'
    a,b=Document(ref),Document(final)
    used={p.style.name for p in a.paragraphs}|{p.style.name for t in a.tables for r in t.rows for c in r.cells for p in c.paragraphs}
    for name in used:
        x,y=a.styles[name],b.styles[name]
        for attr in ['name','size','bold','italic','all_caps']:
            assert getattr(x.font,attr)==getattr(y.font,attr),(name,attr)
        for attr in ['line_spacing','space_before','space_after','left_indent','right_indent','first_line_indent','alignment']:
            assert getattr(x.paragraph_format,attr)==getattr(y.paragraph_format,attr),(name,attr)
    assert len(a.sections)==len(b.sections)==2
    for x,y in zip(a.sections,b.sections):
        for attr in ['page_width','page_height','top_margin','bottom_margin','left_margin','right_margin','header_distance','footer_distance','different_first_page_header_footer']:
            assert getattr(x,attr)==getattr(y,attr),(attr,getattr(x,attr),getattr(y,attr))
    norm=lambda s:s.casefold().replace('ё','е').replace(' ','')
    major=[p for p in a.paragraphs if re.match(r'^[1-8] ',p.text)]
    assert len(major)==8
    for p in major:
        q=next(p2 for p2 in b.paragraphs if norm(p2.text)==norm(p.text))
        assert p.style.name==q.style.name
    assert len(b.tables)==1 and len(b.tables[0].rows)==12 and len(b.tables[0].columns)==5
    ta,tb=a.tables[0],b.tables[0]
    assert [c.w for c in ta._tbl.tblGrid.gridCol_lst]==[c.w for c in tb._tbl.tblGrid.gridCol_lst]
    def props(node):
        return [(etree.QName(n).localname,sorted((etree.QName(k).localname,v) for k,v in n.attrib.items())) for n in node.iter()]
    assert props(ta._tbl.tblPr)==props(tb._tbl.tblPr)
    for i in [0,1]:
        for ca,cb in zip(ta.rows[i].cells,tb.rows[i].cells):
            assert ca.text==cb.text
            assert props(ca._tc.tcPr)==props(cb._tc.tcPr)
    for row in b.tables[0].rows[2:10]:
        assert row.cells[0].text=='' # native Word numbering, no duplicated digits
    assert [b.tables[0].rows[i].cells[0].text for i in [10,11]]==['9.','10.']
    for i in range(2,12):
        # Source timetable values are retained; abbreviated week units are expanded.
        assert re.findall(r'\d+',ta.rows[i].cells[2].text)==re.findall(r'\d+',tb.rows[i].cells[2].text)
    t=text(b)
    for forbidden in ['администратор','4.1.4 ','4.6.1 ','<программы','по вашему проекту','желт']:
        assert forbidden not in t.casefold(),forbidden
    assert '5.4.3 Графы диалогов системы, схемы алгоритмов.' in t
    assert '5.4.2 Концептуальная модель предметной области.' in t
    seven=t[t.index('7 Порядок'):t.index('8 Примечание')].strip().splitlines()
    assert [s for s in seven if s.strip()]==['7 Порядок контроля и приемки','Контроль выполнения будет осуществляться руководителем еженедельно.']
    for path in [final,D/'РПЗ_Самохвалов.docx']:
        with ZipFile(path) as z:
            for name in z.namelist():
                if name.startswith('word/') and name.endswith('.xml'):
                    x=etree.fromstring(z.read(name))
                    for tag in ['highlight','commentReference','commentRangeStart','ins','del']:
                        assert not list(x.iter(qn('w:'+tag))),(path.name,name,tag)
    integrations={}
    with pdfium.PdfDocument(D/'ТЗ_Самохвалов.pdf') as stand:
        assert len(stand)==10
        for name,path in [('Word',Path(word_render)),('TeX',D/'РПЗ_Самохвалов.pdf')]:
            with pdfium.PdfDocument(path) as report:
                texts=[p.get_textpage().get_text_range() for p in report]
                start=next(i for i,t in enumerate(texts) if 'Листов 10' in t)
                for i in range(len(stand)):
                    x=stand[i];y=report[start+i]
                    tx=x.get_textpage();ty=y.get_textpage()
                    assert tx.get_text_range()==ty.get_text_range(),(name,i+1)
                    assert tx.count_chars()==ty.count_chars()
                    if name=='Word':
                        assert ImageChops.difference(x.render(scale=1.5).to_pil(),y.render(scale=1.5).to_pil()).getbbox() is None,(name,i+1)
                    else:
                        for k in range(tx.count_chars()):
                            assert max(abs(c-d) for c,d in zip(tx.get_charbox(k),ty.get_charbox(k)))<0.1,(name,i+1,k)
                integrations[name]={'start_page':start+1,'pages':len(stand),'text_identical':True,
                                    'layout_check':'pixel-identical at 1.5x' if name=='Word' else 'all character bounds within 0.1 pt'}
    result={'status':'passed','template_sha256':sha(ref),'tz_sha256':sha(final),'source_styles_matched':sorted(used),
            'major_sections':8,'table_header_rows':2,'development_stages':10,'yellow_highlight':False,
            'integrations':integrations,'renderer':'Microsoft Word native PDF; TeX rendered with Tectonic',
            'exceptions':'Explicit earlier user edits: no administrator, section 7 one sentence, 5.4.2 generic, 5.4.3 fixed wording, code appendix В; sanitary reference from corrected input.'}
    (ROOT/'reports/template_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--word-render',required=True);check(p.parse_args().word_render)
