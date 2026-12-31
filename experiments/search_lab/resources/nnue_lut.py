"""Stockfish 16의 신경망(.nnue)을 직접 읽어, 엔진을 부르지 않고 정적 점수와 기물별 몫을 찾는다.

표는 세 겹이다.
- psqt: (우리 킹 자리, 기물, 칸)마다 하나씩 있는 값. 한 번 찾는 데 O(1)이다.
- accumulator: 놓인 기물의 행을 더한 벡터. 기물 하나를 빼려면 그 행만 빼면 된다.
- layers: accumulator에서 점수를 내는 작은 층. 여러 판을 한꺼번에 계산한다.

그래서 "이 기물이 없다면 점수가 얼마나 달라지나"를 모든 기물에 대해 엔진 호출 없이 물을 수 있다.
값은 Stockfish의 `eval` 명령이 보여 주는 값과 견주어 확인한다(tests/test_resources.py).
"""

from __future__ import annotations

import hashlib
import os
import struct
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import chess
import numpy as np
import numpy.typing as npt

NET_NAME = "nn-5af11540bbfe.nnue"  # Stockfish 16. 이름은 파일 SHA-256의 앞 12자리다
NET_URL = f"https://tests.stockfishchess.org/api/nn/{NET_NAME}"
CACHE = Path(__file__).parent / "cache"

_VERSION = 0x7AF32F20
_MAGIC = b"COMPRESSED_LEB128"
_HALF = 1536
_PIECES = 704  # 기물 종류 11 x 64칸
_INPUTS = _PIECES * 32
_BUCKETS = 8
_FC0, _FC1 = 16, 32
_OUTPUT_SCALE = 16
_PAWN_VALUE = 328  # Stockfish 16의 NormalizeToPawnValue. 이 값이 1폰이다

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float32]


class NnueUnavailable(RuntimeError):
    """신경망 파일을 찾지 못했다. 다른 값으로 흉내 내지 않고 멈춘다."""


@dataclass(frozen=True)
class Network:
    bias: npt.NDArray[np.int32]
    weight: npt.NDArray[np.int16]
    psqt: npt.NDArray[np.int32]
    fc0_bias: FloatArray  # (8, 16)
    fc0: FloatArray  # (8, 16, 1536)
    fc1_bias: FloatArray
    fc1: FloatArray
    fc2_bias: FloatArray
    fc2: FloatArray


@dataclass(frozen=True)
class StaticEval:
    """백이 볼 때의 센티폰."""

    psqt: float
    positional: float

    @property
    def total(self) -> float:
        return self.psqt + self.positional


# --- 파일 찾기와 읽기 ---------------------------------------------------------------


def find_net_bytes() -> bytes:
    """NNUE_PATH, cache/, 엔진 실행 파일 안에 든 신경망 순서로 찾는다. 지문이 다르면 쓰지 않는다."""
    named = os.environ.get("NNUE_PATH")
    for path in (Path(named) if named else None, CACHE / NET_NAME):
        if path is not None and path.exists():
            data = path.read_bytes()
            if _is_ours(data):
                return data
    for path in _engine_files():
        if (found := _embedded(path)) is not None:
            return found
    raise NnueUnavailable(
        f"{NET_NAME}을 찾지 못했습니다. `python -m experiments.search_lab.resources.nnue_lut --fetch`로 "
        "받거나 NNUE_PATH에 파일 위치를 적어 주세요."
    )


def _is_ours(data: bytes) -> bool:
    return hashlib.sha256(data).hexdigest()[:12] == NET_NAME[3:15]


def _engine_files() -> list[Path]:
    from experiments.search_lab.harness.resources import engine_path

    try:
        return [Path(engine_path())]
    except FileNotFoundError:
        return []


def _embedded(path: Path) -> bytes | None:
    """실행 파일에 묻힌 신경망을 잘라 낸다. 크기는 이 구조에서 정해져 있으므로 지문으로 확인한다."""
    if not path.is_file():
        return None
    data = path.read_bytes()
    head, start = struct.pack("<I", _VERSION), -1
    while (start := data.find(head, start + 1)) >= 0:
        try:
            end = _parse(data, start)[1]
        except (ValueError, struct.error):
            continue
        if _is_ours(data[start:end]):
            return data[start:end]
    return None


def _parse(data: bytes, at: int) -> tuple[Network, int]:
    version, _, size = struct.unpack_from("<III", data, at)
    if version != _VERSION or size > 1000:
        raise ValueError("신경망의 시작이 아님")
    at += 12 + size + 4
    bias, at = _leb128(data, at, _HALF)
    weight, at = _leb128(data, at, _INPUTS * _HALF)
    psqt, at = _leb128(data, at, _INPUTS * _BUCKETS)
    stacks: list[list[npt.NDArray[Any]]] = []
    for _ in range(_BUCKETS):
        at += 4
        stack: list[npt.NDArray[Any]] = []
        for outs, ins in ((_FC0, _HALF), (_FC1, 32), (1, 32)):
            stack.append(np.frombuffer(data, "<i4", outs, at).astype(np.float32))
            at += 4 * outs
            stack.append(
                np.frombuffer(data, np.int8, outs * ins, at).reshape(outs, ins).astype(np.float32)
            )
            at += outs * ins
        stacks.append(stack)
    fc = [np.stack([stack[i] for stack in stacks]) for i in range(6)]
    net = Network(
        bias=bias.astype(np.int32),
        weight=weight.astype(np.int16).reshape(_INPUTS, _HALF),
        psqt=psqt.astype(np.int32).reshape(_INPUTS, _BUCKETS),
        fc0_bias=fc[0],
        fc0=fc[1],
        fc1_bias=fc[2],
        fc1=fc[3],
        fc2_bias=fc[4],
        fc2=fc[5],
    )
    return net, at


def _leb128(data: bytes, at: int, count: int) -> tuple[IntArray, int]:
    if data[at : at + len(_MAGIC)] != _MAGIC:
        raise ValueError("압축 표시가 없음")
    at += len(_MAGIC)
    (size,) = struct.unpack_from("<I", data, at)
    at += 4
    raw = np.frombuffer(data, np.uint8, size, at)
    ends = np.flatnonzero(raw < 128)
    if len(ends) != count:
        raise ValueError("값의 수가 다름")
    starts = np.concatenate((np.zeros(1, np.int64), ends[:-1] + 1))
    lengths = ends - starts + 1
    values = np.zeros(count, np.int64)
    for k in range(int(np.max(lengths))):
        longer = lengths > k
        values[longer] |= (raw[starts[longer] + k].astype(np.int64) & 127) << (7 * k)
    negative = (raw[ends] & 64) != 0
    values[negative] -= np.int64(1) << (7 * lengths[negative])
    return values, at + size


@lru_cache(maxsize=1)
def load() -> Network:
    """압축을 푼 표는 cache/에 저장해, 다음부터는 메모리에 바로 연결한다."""
    folder = CACHE / NET_NAME.removesuffix(".nnue")
    names = tuple(Network.__dataclass_fields__)
    files = [folder / f"{name}.npy" for name in names]
    if not all(f.exists() for f in files):
        net, _ = _parse(find_net_bytes(), 0)
        folder.mkdir(parents=True, exist_ok=True)
        for name, file in zip(names, files, strict=True):
            np.save(file, getattr(net, name))
    return Network(**{n: np.load(f, mmap_mode="r") if n == "weight" else np.load(f)
                      for n, f in zip(names, files, strict=True)})


# --- 표 번호 ------------------------------------------------------------------------


def _build_index() -> npt.NDArray[np.int32]:
    """[보는 쪽][킹 칸][기물 색 == 보는 쪽][기물 종류][칸] → 표의 행 번호."""
    table = np.zeros((2, 64, 2, 7, 64), np.int32)
    for view in (0, 1):  # 0 = 백
        for king in range(64):
            file, rank = king & 7, king >> 3
            own_rank = rank if view == 0 else 7 - rank
            bucket = (7 - own_rank) * 4 + min(file, 7 - file)
            flip = (7 if file < 4 else 0) ^ (0 if view == 0 else 56)
            for mine in (0, 1):
                for kind in range(1, 7):
                    group = 10 if kind == chess.KING else (kind - 1) * 2 + (1 - mine)
                    for square in range(64):
                        row = (square ^ flip) + group * 64 + bucket * _PIECES
                        table[view, king, mine, kind, square] = row
    return table


_INDEX = _build_index()


def _rows(
    pieces: Sequence[tuple[int, chess.Piece]], kings: tuple[int, int]
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    squares = [s for s, _ in pieces]
    kinds = [p.piece_type for _, p in pieces]
    white = np.array([p.color for _, p in pieces], np.int64)
    return (
        _INDEX[0, kings[0], white, kinds, squares],
        _INDEX[1, kings[1], 1 - white, kinds, squares],
    )


# --- 계산 ---------------------------------------------------------------------------


class NnueLut:
    """한 판의 정적 점수와 기물별 몫. 부른 쪽이 lookups를 비용으로 센다."""

    def __init__(self, net: Network | None = None) -> None:
        self._net = net if net is not None else load()
        self.lookups = 0

    def evaluate(self, board: chess.Board) -> StaticEval:
        pieces = list(board.piece_map().items())
        accs, psqts = self._refresh(board, pieces)
        self.lookups += 1
        return self._forward(accs[:, None, :], psqts[:, None, :], board.turn, [len(pieces)])[0]

    def ablations(
        self, board: chess.Board, squares: Iterable[chess.Square]
    ) -> tuple[StaticEval, dict[chess.Square, StaticEval]]:
        """지금 점수와, 칸마다 그 기물만 치운 판의 점수. 킹은 뺄 수 없어 건너뛴다."""
        pieces = list(board.piece_map().items())
        spots = [s for s in squares if (k := board.piece_type_at(s)) and k != chess.KING]
        accs, psqts = self._refresh(board, pieces)
        gone = _rows([(s, p) for s in spots if (p := board.piece_at(s))], self._kings(board))
        stack = np.repeat(accs[:, None, :], len(spots) + 1, axis=1)
        table = np.repeat(psqts[:, None, :], len(spots) + 1, axis=1)
        for side in (0, 1):
            stack[side, 1:] -= self._net.weight[gone[side]]
            table[side, 1:] -= self._net.psqt[gone[side]]
        self.lookups += len(spots) + 1
        counts = [len(pieces)] + [len(pieces) - 1] * len(spots)
        found = self._forward(stack, table, board.turn, counts)
        return found[0], dict(zip(spots, found[1:], strict=True))

    def shares(self, board: chess.Board, squares: Iterable[chess.Square]) -> dict[chess.Square, float]:
        """기물마다 점수에 보태는 몫(백이 볼 때). 치웠을 때 줄어드는 만큼이다."""
        now, without = self.ablations(board, squares)
        return {s: now.total - e.total for s, e in without.items()}

    def psqt_share(self, board: chess.Board, square: chess.Square) -> float:
        """표에서 바로 찾은 기물-칸의 몫. 킹 둘의 자리에 따라 값이 다르다. 백이 볼 때의 센티폰이다."""
        piece = board.piece_at(square)
        if piece is None:
            return 0.0
        self.lookups += 1
        rows, bucket = _rows([(square, piece)], self._kings(board)), self._bucket(chess.popcount(board.occupied))
        white, black = (float(self._net.psqt[rows[side][0], bucket]) for side in (0, 1))
        return _cp((white - black) / 2)

    def king_wing_asymmetry(self, board: chess.Board, square: chess.Square) -> float:
        """상대 킹이 킹사이드에 있을 때와 퀸사이드에 있을 때, 이 기물-칸의 몫이 얼마나 다른가."""
        piece = board.piece_at(square)
        if piece is None or piece.piece_type == chess.KING:
            return 0.0
        self.lookups += 2
        rank = 7 if piece.color else 0
        bucket = self._bucket(chess.popcount(board.occupied))
        view = 1 if piece.color else 0
        values = [
            float(self._net.psqt[_INDEX[view, chess.square(file, rank), 0, piece.piece_type, square], bucket])
            for file in (6, 2)
        ]
        return -_cp((values[0] - values[1]) / 2)

    def pawn_pair(self, board: chess.Board, one: chess.Square, two: chess.Square) -> float:
        """두 폰이 함께 있어서 생기는 몫. 하나씩 치운 변화의 합과 둘 다 치운 변화의 차이다."""
        view = board.copy(stack=False)
        now, without = self.ablations(board, (one, two))
        view.remove_piece_at(one)
        view.remove_piece_at(two)
        return now.total - without[one].total - without[two].total + self.evaluate(view).total

    def _kings(self, board: chess.Board) -> tuple[int, int]:
        white, black = board.king(chess.WHITE), board.king(chess.BLACK)
        if white is None or black is None:
            raise ValueError("킹이 없는 판은 잴 수 없습니다")
        return white, black

    def _refresh(
        self, board: chess.Board, pieces: Sequence[tuple[int, chess.Piece]]
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
        rows = _rows(pieces, self._kings(board))
        net = self._net
        accs = np.stack([net.bias + net.weight[r].sum(axis=0, dtype=np.int32) for r in rows])
        return accs, np.stack([net.psqt[r].sum(axis=0) for r in rows])

    @staticmethod
    def _bucket(count: int) -> int:
        return (count - 1) // 4

    def _forward(
        self,
        accs: npt.NDArray[np.int32],
        psqts: npt.NDArray[np.int32],
        turn: chess.Color,
        counts: Sequence[int],
    ) -> list[StaticEval]:
        """accs는 (보는 쪽, 판, 1536). 판마다 기물 수에 맞는 층을 골라 한꺼번에 계산한다."""
        net, order = self._net, (0, 1) if turn else (1, 0)
        half = _HALF // 2
        clipped = np.clip(accs, 0, 127)
        product = (clipped[:, :, :half] * clipped[:, :, half:]) >> 7
        inputs = np.concatenate([product[s] for s in order], axis=1).astype(np.float32)
        buckets = np.array([self._bucket(c) for c in counts])
        out: list[StaticEval] = [StaticEval(0.0, 0.0)] * len(counts)
        for bucket in np.unique(buckets):
            at = np.flatnonzero(buckets == bucket)
            first = (inputs[at] @ net.fc0[bucket].T + net.fc0_bias[bucket]).astype(np.int64)
            squared = np.minimum((first[:, :15] ** 2) >> 19, 127)
            linear = np.clip(first[:, :15] >> 6, 0, 127)
            hidden = np.zeros((len(at), 32), np.float32)
            hidden[:, :15], hidden[:, 15:30] = squared, linear
            second = (hidden @ net.fc1[bucket].T + net.fc1_bias[bucket]).astype(np.int64)
            last = np.clip(second >> 6, 0, 127).astype(np.float32)
            value = (last @ net.fc2[bucket].T + net.fc2_bias[bucket])[:, 0]
            skip = np.trunc(first[:, 15] * (600 * _OUTPUT_SCALE) / (127 * 64))
            sign = 1 if turn else -1
            for i, k in enumerate(at):
                table = (int(psqts[order[0], k, bucket]) - int(psqts[order[1], k, bucket])) / 2
                out[int(k)] = StaticEval(sign * _cp(table), sign * _cp(float(value[i] + skip[i])))
        return out


def _cp(raw: float) -> float:
    return raw / _OUTPUT_SCALE * 100 / _PAWN_VALUE


def _fetch() -> int:
    import urllib.request

    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"{NET_URL} 에서 약 40MB를 받습니다.")
    with urllib.request.urlopen(NET_URL, timeout=120) as reply:
        data: bytes = reply.read()
    if not _is_ours(data):
        print("받은 파일의 지문이 이름과 다릅니다. 저장하지 않았습니다.", file=sys.stderr)
        return 1
    (CACHE / NET_NAME).write_bytes(data)
    load()
    print(f"{CACHE / NET_NAME}에 저장하고 표를 풀었습니다.")
    return 0


if __name__ == "__main__":
    if "--fetch" in sys.argv:
        raise SystemExit(_fetch())
    load()
    print(f"{NET_NAME}을 쓸 수 있습니다.")
