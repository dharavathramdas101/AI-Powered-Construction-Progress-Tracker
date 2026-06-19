import shutil, pathlib

imgs = sorted(pathlib.Path('data/eth3d/dslr_images').glob('*.JPG'))

t1 = pathlib.Path('data/raw_images_t1')
t2 = pathlib.Path('data/raw_images_t2')

# Clear existing splits
for d in [t1, t2]:
    if d.exists():
        shutil.rmtree(d)
    d.mkdir()

# Even/odd split: both T1 and T2 get images spread across the full scene
# so each half has good spatial coverage and can reconstruct independently
for i, f in enumerate(imgs):
    dest = t1 if i % 2 == 0 else t2
    shutil.copy(f, dest / f.name)

print('T1:', len(list(t1.glob('*.JPG'))), 'images (even indices)')
print('T2:', len(list(t2.glob('*.JPG'))), 'images (odd indices)')
