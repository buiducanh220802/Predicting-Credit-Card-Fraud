"""Render every final Beamer page and record source/kit and PDF checks."""
from pathlib import Path
import hashlib,json,re
import pypdfium2 as pdfium
from pypdf import PdfReader
from PIL import Image,ImageDraw,ImageFont

PROJECT=Path(__file__).resolve().parent
WORK=PROJECT.parent
PDF=PROJECT/'build/main.pdf'
OUT=WORK/'verification/rendered'
OUT.mkdir(exist_ok=True,parents=True)
doc=pdfium.PdfDocument(PDF)
reader=PdfReader(PDF)
pages=[]
for i in range(len(doc)):
    page=doc[i]
    image=page.render(scale=2.4).to_pil().convert('RGB')
    image.save(OUT/f'slide_{i+1:02}.png')
    textpage=page.get_textpage()
    issues=[]
    w,h=page.get_size()
    for c in range(textpage.count_chars()):
        char=textpage.get_text_range(c,1)
        if not char.strip():continue
        try:x0,y0,x1,y1=textpage.get_charbox(c)
        except Exception:continue
        if x0<-.5 or y0<-.5 or x1>w+.5 or y1>h+.5:
            issues.append({'char':char,'box':[x0,y0,x1,y1]})
    pages.append({'page':i+1,'size':[w,h],'text':reader.pages[i].extract_text(),'out_of_page_text':issues})

thumbw,thumbh=480,270
sheet=Image.new('RGB',(3*thumbw,5*(thumbh+24)),(225,225,225))
d=ImageDraw.Draw(sheet)
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
for i in range(len(doc)):
    im=Image.open(OUT/f'slide_{i+1:02}.png').resize((thumbw,thumbh))
    x=(i%3)*thumbw;y=(i//3)*(thumbh+24)
    sheet.paste(im,(x,y));d.text((x+8,y+thumbh+3),f'Slide {i+1}',font=font,fill=(30,30,30))
sheet.save(WORK/'verification/contact_sheet.png')
source=(PROJECT/'main.tex').read_text(encoding='utf-8')
mapping=json.loads((PROJECT/'kit_mapping.json').read_bytes())
fontnames=set()
for p in reader.pages:
    fonts=p.get('/Resources',{}).get('/Font',{})
    if hasattr(fonts,'get_object'):fonts=fonts.get_object()
    for f in fonts.values():fontnames.add(str(f.get_object().get('/BaseFont')))
log=(PROJECT/'build/main.log').read_text(encoding='utf-8',errors='replace')
warnings=[x for x in log.splitlines() if any(s in x for s in ['Overfull','Underfull','Missing character','undefined','not found'])]
report={'pdf':str(PDF),'sha256':hashlib.sha256(PDF.read_bytes()).hexdigest(),'pages':len(doc),
 'frames_in_source':len(re.findall(r'\\begin\{frame\}',source)),'expected_kit_frames':15,
 'kit_sha256':mapping['kit_sha256'],'fonts':sorted(fontnames),'compile_warnings':warnings,'pages_detail':pages}
(WORK/'verification/pdf_inspection.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'pages':len(doc),'frames':report['frames_in_source'],'font_names':sorted(fontnames),
 'warning_count':len(warnings),'out_of_page_chars':{p['page']:len(p['out_of_page_text']) for p in pages if p['out_of_page_text']},
 'renders':str(OUT),'contact_sheet':str(WORK/'verification/contact_sheet.png')},ensure_ascii=False))
