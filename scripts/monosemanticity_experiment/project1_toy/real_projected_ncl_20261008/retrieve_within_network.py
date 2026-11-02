"""Retrieve immutable run and its log using the existing authenticated master."""
import io,sys,tarfile
from pathlib import Path
base=Path(__file__).parent
sys.path.insert(0,str(base.parent/'real_network_ncl_20261008'))
from remote import remote
root='/scratch/idas3/ncl_projected_20261008_v1'
data=remote('test -f '+root+'/within_network_v1/results.json && tar cf - -C '+root+' within_network_v1 logs/within-network-11215821.out').stdout
target=base/'outputs'
if (target/'within_network_v1').exists(): raise RuntimeError('Do not overwrite existing run')
with tarfile.open(fileobj=io.BytesIO(data)) as archive:
 for m in archive.getmembers():
  if m.issym() or m.islnk() or not (target/m.name).resolve().is_relative_to(target.resolve()):
   raise RuntimeError('Unsafe archive')
 archive.extractall(target,filter='data')
print('Retrieved run and job log; original cluster output retained.')
