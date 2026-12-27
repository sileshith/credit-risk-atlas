import io,zipfile,sys
from pathlib import Path
p=Path(sys.argv[1]);q=p.with_name('candidate-font-fixed.pptx')
with zipfile.ZipFile(p) as z, zipfile.ZipFile(q,'w',zipfile.ZIP_DEFLATED) as o:
 for f in z.infolist():
  d=z.read(f.filename)
  if f.filename.endswith('.xlsx') and '/charts/embeddings/' in f.filename:
   buf=io.BytesIO()
   with zipfile.ZipFile(io.BytesIO(d)) as wz, zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as wo:
    for g in wz.infolist():
     b=wz.read(g.filename)
     if g.filename=='xl/styles.xml':
      b=b.replace(b'<x:font />',b'<x:font><x:sz val="11"/><x:name val="Arial"/></x:font>').replace(b'<x:xf />',b'<x:xf fontId="0" numFmtId="0" fillId="0" borderId="0"/>')
     wo.writestr(g,b)
   d=buf.getvalue()
  o.writestr(f,d)
print(q)
