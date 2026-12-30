"""후보 구조의 물리 상수. 부품 근거를 옆에 적고 frozen으로 잠근다.

플래너(planner/*.cpp)와 감사기(verify_physics.py)가 모두 여기의 값을 읽는다. 다만 모든 후보에
똑같이 적용되는 공통 한계(운반 속도, 가속도, 기물 간격)는 감사기 안에 따로 적혀 있어서, 이
파일의 값을 바꿔도 감사를 느슨하게 만들 수 없다.

단위는 mm, 초, 라디안, 와트. 좌표의 원점은 a1 칸의 중심이다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

CELL = 55.0
X_MIN, X_MAX = -3 * CELL, 10 * CELL  # 대피소 바깥 열의 중심
Y_MIN, Y_MAX = 0.0, 7 * CELL  # 1랭크와 8랭크의 중심

# --- 공통 운반 조건 (사용자 지정) --------------------------------------------
V_CARRY = 440.0
A_CARRY = 2400.0

# --- 갠트리 계열 -------------------------------------------------------------
# 빈손 이동은 기존 fast 조건(CoreXYPhysicsConfig의 v_free, a_free)을 그대로 쓴다.
# NEMA17 17HS19-2004S1(0.59N·m, 2A, 3mH)은 24V에서 약 24/(2*2A*3mH)=2000스텝/s, 즉 600rpm까지
# 토크를 유지하고 그 위로는 속도에 반비례한다고 보면 GT2 20T 풀리(회전당 40mm)로 600mm/s인
# 900rpm에서 약 0.28N·m, 벨트 힘 44N이다. 1kg 브릿지를 2,500mm/s2로 미는 힘은 2.5N이다.
V_FREE = 600.0
A_FREE = 2500.0
# MG90S 서보 0.10s/60도(4.8V). 60도 캠 한 번으로 자석을 올리거나 내린다. 기존 fast와 같은 값.
T_LIFT_SERVO = 0.10
# 기존 2헤드 조건에서 사용자가 확정한 브릿지 간격
BRIDGE_GAP_Y = 80.0
# X 레일 브릿지: MGN9 레일(9mm)과 MGN9H 블록(폭 20mm)에 폭 48mm 캐리지. NEMA17(42.3mm)은
# 레일 바깥쪽 끝에 달려 48mm 안에 들어간다. 캐리지끼리 7mm를 남기면 중심 간격 55mm다.
BRIDGE_GAP_X = 55.0

# --- 미니 로봇 ---------------------------------------------------------------
# Zooids(지름 26mm, 최고 740mm/s, 실사용 440mm/s)와 같은 비동축 두 바퀴 배치를 지름 40mm로
# 키운 것. Pololu 30:1 HPCB 6V(10x12x25mm, 무부하 1100rpm)에 지름 22mm 바퀴면 무부하
# 1,267mm/s이므로 600mm/s는 무부하의 47%로 최대 출력점 부근이다.
ROBOT_DIAMETER = 40.0
ROBOT_MARGIN = 3.0
ROBOT_TURN_SPEED = 12.6  # 720도/s. 바퀴 간격 34mm이면 바퀴 속도 214mm/s
ROBOT_TURN_ACCEL = 100.0  # 바퀴 가속도 1,700mm/s2
ROBOT_TURN_SETTLE = 0.08  # 60Hz 위치 제어(Zooids)의 약 5주기
T_LIFT_ROBOT = 0.12  # 지름 40mm 안에 드는 2g급 서보는 MG90S보다 느리다고 보고 20% 늘렸다

# --- 코일 어레이 -------------------------------------------------------------
# coil_model.py의 계산: 지름 54mm, 8층 PCB(코일당 2층, 66턴, 3.7옴), 2.5A에서 23W.
# 반칸을 끌어오는 데 0.245초. 24V 10A 전원의 80%인 192W를 23.3W로 나누면 8개다.
COIL_MOVE_S = 0.25
COIL_SETTLE_S = 0.06  # 스틱-슬립으로 멈춘 위치를 홀센서로 확인하고 흔들림이 가라앉는 시간
COIL_POWER_W = 23.3
COIL_MAX_ACTIVE = 8
COIL_ISOLATION = CELL  # 55mm에서 자석끼리 71mN으로 밀고 정지 마찰은 88mN이다. 41mm면 231mN
# 지름 54mm, 두께 1.6mm인 FR4 원판은 약 7J/K인데 겹친 코일 네 개가 나눠 쓴다. 구리를 더해 2J/K로
# 보고, 리셋하는 수십 초 동안은 열이 빠져나가지 않는다고 가정한다.
COIL_HEAT_J_PER_K = 2.0
COIL_MAX_RISE_K = 45.0  # 주변 25도에서 70도까지. 아크릴의 사용 온도 상한에 맞춘다

# --- 전원 --------------------------------------------------------------------
# 모든 구동기가 한꺼번에 최대로 일하는 경우로 계산하므로 일정과 관계없이 지켜진다.
PSU_W = 24.0 * 10.0
PSU_DERATING = 0.8  # 연속으로 쓸 수 있는 비율
STEPPER_W = 2 * 2.0**2 * 1.6  # 17HS19-2004S1: 두 상 모두 정격 2A, 상저항 1.6옴
SERVO_W = 4.8 * 0.7  # MG90S 구속 전류를 0.7A로 본 값
STEPPERS_PER_BRIDGE = 2  # 레일 방향과 가로 방향에 하나씩
# 로봇은 배터리로 달린다. 60g 로봇을 2,500mm/s2로 미는 힘은 0.15N, 바퀴마다 0.8mN·m로 구속
# 토크(44mN·m)의 2%다. 전류는 무부하 0.15A의 두 배로 넉넉히 잡는다.
ROBOT_W = 2 * 6.0 * 0.3 + SERVO_W
ROBOT_BATTERY_W = 3.7 * 0.3 * 10  # 1셀 300mAh 리튬폴리머를 10C로 쓸 때

Kind = Literal["bridge", "robot", "coil"]


@dataclass(frozen=True)
class Spec:
    """후보 하나의 기구 조건."""

    key: str
    title: str
    kind: Kind
    actuators: int
    # 브릿지 계열: 레일 방향(0이면 X, 1이면 Y), 이웃 브릿지의 최소 간격, 자석 위치(칸 단위)
    axis: int = 1
    gap: float = 0.0
    slots: tuple[tuple[int, int], ...] = ((0, 0),)
    t_lift: float = T_LIFT_SERVO
    v_free: float = V_FREE
    a_free: float = A_FREE

    @property
    def slot_offsets(self) -> tuple[tuple[float, float], ...]:
        return tuple((x * CELL, y * CELL) for x, y in self.slots)


def peak_power(spec: Spec) -> tuple[float, float]:
    """(동시에 쓸 수 있는 최대 전력, 허용 전력). 로봇은 한 대 기준이다."""
    if spec.kind == "robot":
        return ROBOT_W, ROBOT_BATTERY_W
    if spec.kind == "coil":
        return COIL_MAX_ACTIVE * COIL_POWER_W, PSU_W * PSU_DERATING
    each = STEPPERS_PER_BRIDGE * STEPPER_W + len(spec.slots) * SERVO_W
    return spec.actuators * each, PSU_W * PSU_DERATING


def turn_time(angle: float) -> float:
    """제자리 선회와 정착에 드는 최소 시간."""
    angle = abs(angle)
    if angle < 1e-9:
        return 0.0
    if angle <= ROBOT_TURN_SPEED**2 / ROBOT_TURN_ACCEL:
        spin = 2 * math.sqrt(angle / ROBOT_TURN_ACCEL)
    else:
        spin = angle / ROBOT_TURN_SPEED + ROBOT_TURN_SPEED / ROBOT_TURN_ACCEL
    return spin + ROBOT_TURN_SETTLE


SPECS: dict[str, Spec] = {
    spec.key: spec
    for spec in (
        Spec("A0", "기존 2헤드(고속)", "bridge", 2, axis=1, gap=BRIDGE_GAP_Y),
        Spec("A", "듀얼 갠트리", "bridge", 2, axis=1, gap=BRIDGE_GAP_Y),
        Spec("B", "4연 자석 듀얼 갠트리", "bridge", 2, axis=1, gap=BRIDGE_GAP_Y,
             slots=((0, 0), (1, 0), (2, 0), (3, 0))),
        Spec("C", "PCB 코일 어레이", "coil", 0, t_lift=0.0),
        Spec("D", "차동구동 미니 로봇 4대", "robot", 4, t_lift=T_LIFT_ROBOT),
        Spec("E1", "X 레일 4브릿지", "bridge", 4, axis=0, gap=BRIDGE_GAP_X),
        Spec("E2", "X 레일 3브릿지 x 3연 자석", "bridge", 3, axis=0, gap=BRIDGE_GAP_X,
             slots=((0, 0), (0, 1), (0, 2))),
    )
}
