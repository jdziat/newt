#!/usr/bin/env python3
"""Qualify local LTX-2.5 assets for the external Lightricks trainer.
No weights are modified. Layout inspection is not numerical training qualification.
"""
import argparse, hashlib, json, subprocess
from pathlib import Path

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def weight_inventory(root):
 """Resolve indexed shard names, rejecting missing or escaping component files."""
 inventory = {}
 for component in ('transformer', 'text_encoder', 'vae', 'audio_vae'):
  directory = root / component
  indices = sorted(directory.glob('*.safetensors.index.json'))
  files = set()
  errors = []
  if indices:
   for index in indices:
    weight_map = json.loads(index.read_text()).get('weight_map', {})
    if not isinstance(weight_map, dict) or not weight_map:
     errors.append('empty or invalid weight_map: ' + index.name)
     continue
    for filename in weight_map.values():
     if not isinstance(filename, str) or Path(filename).name != filename:
      errors.append('invalid shard path')
      continue
     files.add(filename)
  else:
   files.update(p.name for p in directory.glob('*.safetensors'))
  if not files:
   errors.append('no safetensor weights')
  for filename in sorted(files):
   path = directory / filename
   if not path.is_file() or path.is_symlink() or path.stat().st_size < 8:
    errors.append('missing or invalid weight file: ' + filename)
  inventory[component] = {'files': sorted(files), 'errors': errors,
                          'files_present': bool(files) and not errors}
 return inventory

def main():
 p=argparse.ArgumentParser(); p.add_argument('--model-dir',required=True); p.add_argument('--trainer-revision',required=True); p.add_argument('--trainer-repo',required=True); p.add_argument('--out',required=True); a=p.parse_args()
 root=Path(a.model_dir); repo=Path(a.trainer_repo)
 required=[root/'transformer/config.json',root/'text_encoder/config.json',root/'vae/config.json',root/'audio_vae/config.json',root/'model_index.json']
 missing=[str(x) for x in required if not x.is_file()]
 if missing: raise SystemExit('missing LTX components: '+', '.join(missing))
 try: actual=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
 except Exception as e: raise SystemExit('trainer repo is not a git checkout: '+str(e))
 if actual != a.trainer_revision: raise SystemExit(f'trainer revision mismatch: expected {a.trainer_revision}, got {actual}')
 trainer_files=[repo/'packages/ltx-trainer/scripts/train.py',repo/'packages/ltx-trainer/scripts/process_dataset.py',repo/'packages/ltx-trainer/src/ltx_trainer/trainer.py']
 missing_trainer=[str(x) for x in trainer_files if not x.is_file()]
 if missing_trainer: raise SystemExit('missing upstream trainer files: '+', '.join(missing_trainer))
 config=json.loads((root/'transformer/config.json').read_text())
 if config.get('_class_name') != 'LTX2VideoTransformer3DModel': raise SystemExit('unexpected transformer class: '+str(config.get('_class_name')))
 inventory=weight_inventory(root)
 result={'qualified':False,'status':'layout_inspected','reason':'Numerical forward/backward and exact upstream checkpoint compatibility have not been validated','weight_inventory':inventory,'all_component_files_present':all(x['files_present'] for x in inventory.values()),'trainer_revision':actual,'model_dir':str(root.resolve()),'transformer_class':config['_class_name'],'components':{str(x.relative_to(root)):sha(x) for x in required},'trainer_entrypoints':[str(x.relative_to(repo)) for x in trainer_files]}
 Path(a.out).parent.mkdir(parents=True,exist_ok=True); tmp=Path(a.out).with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2)+'\n'); tmp.replace(a.out); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
