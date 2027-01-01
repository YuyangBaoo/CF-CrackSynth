"""Prepare an RGB and label subset of the public Xu archive without writing point clouds."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import re
import libarchive
from point_checks.files import digest, verify, save, file_sha


def build():
    data = Path('sources')
    archive = data / 'xu.rar'
    verify(archive, '9eb84c27c7a086c8a9779e7290c064ca43df6a17d857626769a1c03af17b499e')
    sums = {}
    tmp = data / 'xu.zip.part'
    with libarchive.file_reader(str(archive)) as src, ZipFile(tmp, 'w', compression=ZIP_DEFLATED, compresslevel=1) as out:
        for item in src:
            k = item.pathname
            if re.fullmatch(r'mydata/(?:RGB/[0-9]+\.png|JSON/[0-9]+\.json)', k):
                assert k not in sums
                content = b''.join(item.get_blocks())
                sums[k] = digest(content)
                out.writestr(k, content)
                if len(sums) % 250 == 0:
                    print(len(sums), flush=True)
    assert len(sums) == 2000
    with ZipFile(tmp) as z:
        assert all(digest(z.read(k)) == h for k, h in sums.items())
    tmp.replace(data / 'xu.zip')
    save(data / 'xu.json', sums)
    print('Xu subset', file_sha(data / 'xu.json'))


if __name__ == '__main__':
    build()
