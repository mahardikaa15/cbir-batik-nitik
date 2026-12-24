"""Jalankan SEKALI (di Colab atau laptop) untuk membuat folder gallery/ bagi aplikasi.
Contoh: python prepare_gallery.py --data "/content/dataset" --models models --out gallery
"""
import argparse, glob, os, re, zipfile
import numpy as np, pandas as pd, cv2
import cbir

FILE_RE = re.compile(r'^(\d+)\s+(.+?)\s+(\d)(?:_rotate_(\d+))?\.jpe?g$', re.I)
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--models', default='models')
ap.add_argument('--out', default='gallery')
a = ap.parse_args()


def scan(root):
    return sorted((p for p in glob.glob(os.path.join(root, '**', '*'), recursive=True)
                   if FILE_RE.match(os.path.basename(p))), key=os.path.basename)


paths = scan(a.data)
if not paths:
    for z in glob.glob(os.path.join(a.data, '**', '*.zip'), recursive=True):
        zipfile.ZipFile(z).extractall('/tmp/dataset')
    paths = scan('/tmp/dataset')
assert len(paths) == 960, f'Ditemukan {len(paths)} citra, diharapkan 960'

os.makedirs(os.path.join(a.out, 'images'), exist_ok=True)
rows, originals = [], []
for i, p in enumerate(paths):
    m = FILE_RE.match(os.path.basename(p))
    rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    originals.append(rgb)
    thumb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(a.out, 'images', f'{i:03d}.jpg'), cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    rows.append(dict(idx=i, file=f'images/{i:03d}.jpg', cls=int(m.group(1)) - 1, name=m.group(2),
                     source=int(m.group(3))))
pd.DataFrame(rows).to_csv(os.path.join(a.out, 'meta.csv'), index=False)

for w in sorted(glob.glob(os.path.join(a.models, '*.weights.h5'))):
    sc, name, seed = cbir.parse_name(os.path.basename(w))
    model = cbir.build_model(w, name)
    size = cbir.APPS[name][1]
    imgs = [cbir.preprocess(o, size, sc == 3) for o in originals]
    F = cbir.extract(model, imgs).astype('float32')
    np.save(os.path.join(a.out, 'features_' + os.path.basename(w).replace('.weights.h5', '') + '.npy'), F)
    print('fitur tersimpan:', w, F.shape)
