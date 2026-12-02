"""Case-local response transaction lock, including output compression."""
from contextlib import contextmanager
from pathlib import Path
import fcntl
from production_common import NativeTarget


@contextmanager
def response_transaction(cache,key):
    directory=Path(cache)/'.response_transactions';directory.mkdir(parents=True,exist_ok=True)
    with (directory/(key+'.lock')).open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(lock.fileno(),fcntl.LOCK_UN)


class HCPNativeTarget(NativeTarget):
    def evaluate(self,theta,task):
        key=self.runner.cache_key(theta,task)
        with response_transaction(self.runner.cache,key):return super().evaluate(theta,task)

    def save_observation(self,outdir):
        # Simultaneous DA/MH startup publishes identical observation metadata.
        # Serialize the full NPZ/JSON publication, including its temporary files.
        with response_transaction(outdir,'observation-metadata-publication'):
            return super().save_observation(outdir)
