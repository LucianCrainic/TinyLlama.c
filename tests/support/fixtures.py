"""Dependency-free, deterministic checkpoints; not representative language models."""
import array
import math
import struct
from pathlib import Path

CONFIG = (4, 8, 2, 2, 1, 128010, 32)
# B: two KV heads and an even/odd vocabulary, so the model can be split over two sockets; Q8 group size 4 keeps the
# per-socket column slices (8 and 16) aligned to groups.
TP_CONFIG = (16, 32, 2, 4, 2, 128010, 64)
TP_ODD_CONFIG = (16, 32, 2, 4, 2, 128011, 64)
# B/D1 with a Q8 group size of 64, the AMX-INT8 minimum: each socket's slices (64 and 128 values) are whole groups.
TP_WIDE_CONFIG = (128, 256, 2, 4, 2, 128010, 64)
# N ranks: eight KV heads, so the model splits over 2, 4 and 8 ranks; at 8 ranks each rank's slices (dim / 8 = 64 and
# hidden / 8 = 128 values) are whole groups of 64 and whole AMX k-steps.
TP8_CONFIG = (512, 1024, 2, 8, 8, 128010, 64)


def floats(n, phase):
    return array.array('f', (0.12 * math.sin(i * 0.71 + phase) for i in range(n)))


def create(root, shared=True, zero=False, stop=None, seq_len=None, config=None, gs=2):
    """`config` is (dim, hidden, layers, heads, kv_heads, vocab, seq); `gs` the Q8_0 group size (it must divide dim and hidden).
    gs=0 quantizes every matrix row as one group (per-channel INT8): upgrade_v3(..., gs=0, int8_version=4) then gives
    the version 4 header it needs."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    d, h, layers, heads, kvheads, v, seq = config or CONFIG
    if seq_len is not None:
        seq = seq_len
    kv = d // heads * kvheads
    emb = floats(v * d, 0.2)
    norms = array.array('f', [1] * (layers * d))
    matrices = [(d*d, 1), (d*kv, 2), (d*kv, 3), (d*d, 4), (d*h, 5), (h*d, 6), (d*h, 7)]
    weights = [emb] + [floats(n, phase + layer) for n, phase in matrices for layer in range(layers)]
    if not shared:
        classifier = array.array('f', [0] * (v*d))
        classifier[65*d:66*d] = array.array('f', [10, -10] * (d // 2))
        weights.append(classifier)
    if stop:
        if shared:
            raise ValueError('stop fixtures require separate classifier')
        emb[:] = array.array('f', [1,0,0,0]) * v
        if stop == 'after_one':
            emb[65*d] = -1
        weights = [emb] + [array.array('f', [0]) * len(w) for w in weights[1:]]
        weights[-1][128001*d] = 100 if stop == 'first' else -100
        if stop == 'after_one':
            weights[-1][65*d] = 100
    if zero:
        weights = [array.array('f', [0]) * len(w) for w in weights]
    with (root/'fp32.bin').open('wb') as f:
        f.write(struct.pack('<7i', d, h, layers, heads, kvheads, v if shared else -v, seq))
        f.write(emb.tobytes() if not zero else bytes(len(emb)*4))
        f.write(norms.tobytes())
        for w in weights[1:1+4*layers]:
            f.write(w.tobytes())
        f.write(norms.tobytes())
        for w in weights[1+4*layers:1+7*layers]:
            f.write(w.tobytes())
        f.write(array.array('f', [1]*d).tobytes())
        f.write(bytes(seq*(d//heads)*4))
        if not shared:
            f.write(weights[-1].tobytes())
    with (root/'int8.bin').open('wb') as f:
        header = struct.pack('<Ii7iBi', 0x616b3432, 2, d, h, layers, heads, kvheads, v, seq, int(shared), gs)
        f.write(header + bytes(256-len(header)))
        f.write(norms.tobytes()*2 + array.array('f', [1]*d).tobytes())
        for index, w in enumerate(weights):
            q, scales = array.array('b'), array.array('f')
            # per-channel: one group per row, the matrix input width (hidden for the W2 block, dim for the rest)
            group = gs or (h if 1 + 5*layers <= index < 1 + 6*layers else d)
            for i in range(0, len(w), group):
                block = w[i:i+group]
                scale = max(map(abs, block))/127
                scales.append(scale)
                q.extend(round(x/scale) if scale else 0 for x in block)
            f.write(q.tobytes())
            f.write(scales.tobytes())
    with (root/'tokenizer.bin').open('wb') as f:
        f.write(struct.pack('<I', 24))
        for i in range(v):
            piece = bytes([i-3]) if 3 <= i < 259 else f'<token{i}>'.encode()
            f.write(struct.pack('<fi', -i, len(piece)) + piece)
    return root


def upgrade_v3(root, *, epsilon=1e-5, theta=500000., scaling=False, config=None, gs=2, int8_version=3):
    """Upgrade an already generated legacy fixture without ML dependencies (int8_version=4 with gs=0: per-channel)."""
    root = Path(root)
    cfg = config or CONFIG
    d, h, layers, heads, kvheads, vocab, seq = cfg
    base = vocab - 10  # the ten special tokens end the vocabulary (128000 for the 128010-token default)
    fp = (root/'fp32.bin').read_bytes()
    shared = struct.unpack_from('<i', fp, 20)[0] > 0
    def header(precision, gs, version=3):
        data = bytearray(256)
        struct.pack_into('<9I', data, 0, 0x616b3432, version, *cfg)
        struct.pack_into('<3I2fI3f3I4i', data, 36, precision, shared, gs, epsilon, theta,
                         int(scaling), 32., 1., 4., 8192, seq, d//heads, base, base + 1, base + 9, base + 8)
        data[100:116] = b'synthetic-phase2'
        return data
    # The v0 unused frequency arrays precede an optional classifier.
    before_tables = len(fp) - seq*(d//heads)*4 - (0 if shared else vocab*d*4)
    payload = fp[28:before_tables] + fp[before_tables+seq*(d//heads)*4:]
    (root/'fp32.bin').write_bytes(header(0, 0) + payload)
    quant = (root/'int8.bin').read_bytes()
    (root/'int8.bin').write_bytes(header(1, gs, int8_version) + quant[256:])
    original = (root/'tokenizer.bin').read_bytes()
    data = bytearray(struct.pack('<4I7iI', 0x336b6f74, 2, vocab, base, 24,
                                base, base + 1, base + 9, base + 8, base + 6, base + 7, 0))
    offset = 4
    for rank in range(vocab):
        _, length = struct.unpack_from('<fi', original, offset)
        offset += 8
        data.extend(struct.pack('<fI', rank, length))
        data.extend(original[offset:offset+length])
        offset += length
    (root/'tokenizer.bin').write_bytes(data)
    return root


# The real Llama 3 shapes, for planning checks: (dim, hidden, layers, heads, kv_heads, vocab, seq), whether the
# classifier is tied to the embedding, and the llama3 RoPE scaling factor.
LLAMA3_SHAPES = {
    '1b': ((2048, 8192, 16, 32, 8, 128256, 131072), True, 32.),    # Llama 3.2 1B
    '8b': ((4096, 14336, 32, 32, 8, 128256, 131072), False, 8.),   # Llama 3.1 8B
    '70b': ((8192, 28672, 80, 64, 8, 128256, 131072), False, 8.),  # Llama 3.1 70B
}


def checkpoint_bytes(config, shared, gs=None):
    """The size checkpoint_open expects of a version 3 file: FP32 with gs None, else Q8_0 with group size gs."""
    d, h, layers, heads, kvheads, vocab, _ = config
    kv = d // heads * kvheads

    def tensor(count):
        return count * 4 if gs is None else count + count // gs * 4

    matrices = layers * (2 * tensor(d * d) + 2 * tensor(d * kv) + 3 * tensor(d * h))
    return 256 + (2 * layers + 1) * d * 4 + tensor(vocab * d) * (1 if shared else 2) + matrices


def sparse_checkpoint(path, shape, gs=None):
    """A version 3 checkpoint with the shape LLAMA3_SHAPES[shape] (FP32 with gs None, for run; else Q8_0 with group size
    gs, for runq) whose header is real and whose tensors are a hole: the header is written and the file truncated to
    its full size, so no weight byte takes space. --plan-only reads the header only; loading it reads zeros."""
    config, shared, factor = LLAMA3_SHAPES[shape]
    d, h, layers, heads, kvheads, vocab, seq = config
    header = bytearray(256)
    struct.pack_into('<9I', header, 0, 0x616b3432, 3, *config)
    struct.pack_into('<3I2fI3f3I4i', header, 36, 0 if gs is None else 1, int(shared), gs or 0, 1e-5, 500000., 1,
                     factor, 1., 4., 8192, seq, d // heads, 128000, 128001, 128009, 128008)
    name = f'sparse-llama3-{shape}'.encode()
    header[100:100 + len(name)] = name
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        f.write(header)
        f.truncate(checkpoint_bytes(config, shared, gs))
    return path


if __name__ == '__main__':
    import sys
    create(sys.argv[1])
