"""Twelve shared native execution slots (root allocation after FCC/BCC completion) for concurrent HCP study processes."""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import threading
import time

_guard=threading.Lock()
_owned=set()
DEFAULT_DIRECTORY=Path(__file__).resolve().parent/'.native_worker_slots'


@contextmanager
def native_slot(directory=DEFAULT_DIRECTORY,slots=12):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    acquired=None
    while acquired is None:
        for index in range(slots):
            with _guard:
                if index in _owned:continue
                _owned.add(index)
            stream=None
            try:
                stream=(directory/f'{index}.lock').open('a+')
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                if stream:stream.close()
                with _guard:_owned.remove(index)
                continue
            except BaseException:
                if stream:stream.close()
                with _guard:_owned.remove(index)
                raise
            acquired=(index,stream);break
        if acquired is None:time.sleep(.01)
    index,stream=acquired
    try:yield
    finally:
        fcntl.flock(stream.fileno(),fcntl.LOCK_UN);stream.close()
        with _guard:_owned.remove(index)
