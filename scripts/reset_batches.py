"""DVIDS quarantine batches only. Do not scan unrelated or protected directories."""
def batch_files(folder, pattern=''):
    for prefix in ('reset_*','behavior4'):
        yield from folder.glob(prefix+'/'+pattern if pattern else prefix)
