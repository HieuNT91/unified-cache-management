"""Request tags and the read-only chunk store of a prompt-scoped cache (CPU importable)."""
from ucm.sparse.prophetkv.lifecycle import TrackedStore


def request_phase(request_id, layouts):
    parts = request_id.split(':')
    if len(parts) != 4 or parts[1] not in layouts or parts[2] not in ('populate', 'read'):
        raise RuntimeError('Unknown temporary-cache request')
    return parts[2], layouts[parts[1]]


class TemporaryStore(TrackedStore):
    """Only explicitly tagged construction requests may write to the backend."""
    writable = False

    def dump_data(self, *args, **kwargs):
        if not self.writable:
            raise RuntimeError('Temporary KV is read-only during inference')
        return super().dump_data(*args, **kwargs)
