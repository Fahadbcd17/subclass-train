import csv
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "prepared_data"
OUT.mkdir(exist_ok=True)

def image_path(name):
    parts = Path(name.replace('\\', '/')).parts
    if 'beach_final_v1' in parts:
        return ROOT / 'beach_final_v1' / Path(*parts[parts.index('beach_final_v1') + 1:])
    if 'male_20261112' in parts:
        return ROOT / 'male_20261112' / Path(*parts[parts.index('male_20261112') + 1:])
    return ROOT / name

rows, missing = [], []
stats = Counter()
for group in ('beach', 'male'):
    for xml in sorted((ROOT / group).rglob('annotations.xml')):
        match = re.search(r'job_(\d+)', str(xml))
        job_id = match.group(1) if match else 'unknown'
        tree = ET.parse(xml)
        for image in tree.findall('.//image'):
            name = image.get('name', '')
            path = image_path(name)
            if not path.is_file():
                missing.append((group, job_id, name, str(path)))
                continue
            stats[(group, 'matched_images')] += 1
            for index, box in enumerate(image.findall('box')):
                attrs = {a.get('name'): (a.text or '').strip() for a in box.findall('attribute')}
                row = dict(group=group, job_id=job_id, image_name=name, image_path=str(path),
                           box_index=index, label=box.get('label', ''),
                           xtl=box.get('xtl', ''), ytl=box.get('ytl', ''),
                           xbr=box.get('xbr', ''), ybr=box.get('ybr', ''))
                row.update(attrs)
                rows.append(row)
                stats[(group, 'boxes')] += 1

fields = ['group','job_id','image_name','image_path','box_index','label','xtl','ytl','xbr','ybr']
fields += sorted(set().union(*(r.keys() for r in rows)) - set(fields)) if rows else []
with (OUT / 'annotations.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
with (OUT / 'missing_images.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['group','job_id','xml_image_name','expected_local_path'])
    writer.writerows(missing)
for key, value in sorted(stats.items()):
    print(*key, value)
print('missing_images', len(missing))
print('output', OUT)
