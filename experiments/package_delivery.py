"""Package source, saved experiments and reviewed documents with SHA-256 manifest."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'新流体问题研究资料.zip'
EXCLUDE_PARTS={'.git','.venv','__pycache__','.build','.DS_Store','.gitkeep'}
EXCLUDE_SUFFIX={'.log','.blg','.aux','.bbl','.bcf','.run.xml','.pyc'}

def selected():
 for p in sorted(ROOT.rglob('*')):
  rel=p.relative_to(ROOT)
  if not p.is_file() or any(part in EXCLUDE_PARTS for part in rel.parts):continue
  if p==DEST or p.name=='文件清单.json' or p.suffix in EXCLUDE_SUFFIX:continue
  if str(rel)=='报告源文件/report.pdf':continue
  yield p

files=list(selected())
manifest={'hash':'SHA-256','description':'交付文件校验；历史实验内的provenance哈希仍对应各自运行时版本。清单不包含自身和压缩包。',
          'files':{str(p.relative_to(ROOT)):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files}}
(ROOT/'文件清单.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
with zipfile.ZipFile(DEST,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as archive:
 for p in [*files,ROOT/'文件清单.json']:archive.write(p,'新流体问题研究资料/'+str(p.relative_to(ROOT)))
with zipfile.ZipFile(DEST) as archive:
 assert archive.testzip() is None
 for rel,data in manifest['files'].items():
  b=archive.read('新流体问题研究资料/'+rel)
  assert len(b)==data['bytes'] and hashlib.sha256(b).hexdigest()==data['sha256'],rel
 assert len(archive.namelist())==len(files)+1
print(json.dumps({'archive':str(DEST),'files':len(files)+1,'bytes':DEST.stat().st_size,'sha256':hashlib.sha256(DEST.read_bytes()).hexdigest()},ensure_ascii=False,indent=2))
