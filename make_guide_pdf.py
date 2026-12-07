"""
Convert the original Presentation_Guide.md into a PDF.
This is a presentation helper, not part of training or evaluating the final project.
"""
from pathlib import Path
from xml.sax.saxutils import escape
import re
from reportlab.platypus import SimpleDocTemplate,Paragraph,PageBreak,Table,TableStyle,KeepTogether
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors

root=Path(__file__).parent
"This helper expects the DejaVu fonts supplied by Ubuntu; the README lists the font dependency."
fontroot=Path('/usr/share/fonts/truetype/dejavu')
pdfmetrics.registerFont(TTFont('Guide',str(fontroot/'DejaVuSans.ttf')))
pdfmetrics.registerFont(TTFont('Guide-Bold',str(fontroot/'DejaVuSans-Bold.ttf')))
pdfmetrics.registerFontFamily('Guide',normal='Guide',bold='Guide-Bold',italic='Guide',boldItalic='Guide-Bold')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='GuideBody',fontName='Guide',fontSize=10,leading=14,spaceAfter=8,textColor=colors.HexColor('#314c56')))
styles.add(ParagraphStyle(name='GuideQuestion',parent=styles['GuideBody'],fontName='Guide-Bold',spaceBefore=8,spaceAfter=5,keepWithNext=True))
for name in ['Heading1','Heading2']:
    styles[name].fontName='Guide-Bold';styles[name].textColor=colors.HexColor('#143d47')
styles['Heading1'].fontSize=20
styles['Heading2'].fontSize=16
styles['Heading2'].spaceBefore=10
def para(s,style='GuideBody'):
    "Escape the source text before turning the supported bold markup into a PDF paragraph."
    return Paragraph(re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',escape(s)),styles[style])
story=[];buffer=[];table=[]
def flush():
    "Join buffered text lines and add the paragraph to the presentation guide."
    if buffer:
        s=' '.join(buffer);buffer.clear()
        story.append(para(s,'GuideQuestion' if s.startswith('**') and s.endswith('**') else 'GuideBody'))
def flush_table():
    "Turn a buffered three-column Markdown table into a repeated-header PDF table."
    if table:
        rows=[[para(c) for c in row] for row in table]
        t=Table(rows,colWidths=[80,145,285],repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dff2ef')),('LINEBELOW',(0,0),(-1,-1),.5,colors.HexColor('#d7e3e5')),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        story.append(t);table.clear()
"Read the guide one line at a time and handle headings, paragraphs, and simple tables."
for line in (root/'Presentation_Guide.md').read_text().splitlines():
    if line.startswith('|'):
        flush()
        if not re.match(r'^\|[\s|:-]+$',line):table.append([c.strip() for c in line.strip('|').split('|')])
        continue
    flush_table()
    if line.startswith('# '):flush();story.append(Paragraph(escape(line[2:]),styles['Heading1']))
    elif line.startswith('## '):
        flush()
        if line[3:] in ['Speaking script','Questions to prepare for','Use the remaining preparation time']:story.append(PageBreak())
        story.append(Paragraph(escape(line[3:]),styles['Heading2']))
    elif line=='**What the results show**':
        flush();story.append(PageBreak());story.append(Paragraph('Speaking script, continued',styles['Heading2']));buffer.append(line)
    elif re.match(r'^\d+\. ',line):flush();story.append(para(line))
    elif not line.strip():flush()
    else:buffer.append(line)
flush();flush_table()
def footer(c,d):
    "Add the original presentation date and page number. This guide belongs to the earlier pilot."
    c.setFont('Guide',7.5);c.setFillColor(colors.HexColor('#607b83'))
    c.drawString(42,24,'Harper Hill | Warehouse beam selection pilot | December 2, 2026')
    c.drawRightString(565,24,str(d.page))
SimpleDocTemplate(str(root/'Presentation_Guide.pdf'),rightMargin=42,leftMargin=42,topMargin=38,bottomMargin=42,title='Five-minute presentation guide',author='Harper Hill').build(story,onFirstPage=footer,onLaterPages=footer)
