# -*- coding: utf-8 -*-  # 한글 주석/문자가 포함되므로 UTF-8 인코딩을 명시
"""
gaze_tasks.py — corner-based calibration  # 스크립트 개요 설명(문서 문자열)
- 시작 3초 PREPARE → 8점 캘리브(각 2초, 초반 0.35초 무시)
- ★ 캘리브 점: '타일의 중심'이 아니라 '타일 모서리'에 표시
  · 상단 행 타일 → 윗모서리, 하단 행 타일 → 아랫모서리
  · 좌측 2열 타일 → 좌모서리, 우측 2열 타일 → 우모서리
- NEXT → 2분할 과제(3회) → 8분할 과제(5회)
- 매 프레임 CSV 로그 기록
"""

import os, time, random, warnings  # 표준 라이브러리: 환경, 시간, 난수, 경고 제어
import numpy as np                # 수치 연산(배열, 선형대수, 클램프 등)
import pandas as pd               # 표 데이터를 CSV로 저장
import cv2                        # OpenCV: 카메라 프레임, 그리기, UI 처리
import mediapipe as mp            # MediaPipe: FaceMesh/iris 랜드마크 검출

# 로그 억제(선택)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # TF/mediapipe 내부 로그 레벨 하향
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype()", category=UserWarning)
# ↑ protobuf의 폐기 예정 경고를 숨겨 콘솔을 깔끔하게 유지

# ===== 설정 =====
WIN_NAME = "Gaze Tasks"           # OpenCV 윈도우 타이틀
MIRROR = True                     # 카메라를 셀피처럼 좌우 반전해 표시할지
TRY_CAM_INDEX = [1, 0]            # 전면(1) 우선, 실패 시 0번 장치 시도
EMA_ALPHA = 0.6                   # 시선 좌표(u,v)에 대한 EMA 필터 가중치(이전값 보존)
REST_MS = 3000                    # 시작 전 준비/휴지 시간(ms) = 3초
CALIB_DOT_MS = 2000               # 캘리브레이션 각 점 유지 시간(ms) = 2초
GRACE_MS = 350                    # 각 점 시작 직후 무시할 초기 구간(ms) = 0.35초
TWO_TRIALS = 3                    # 2분할 과제 반복 횟수
EIGHT_TRIALS = 5                  # 8분할 과제 반복 횟수
DWELL_MS = 1000                   # 목표 타일 연속 응시 필요 시간(ms) = 1초
BUTTON_RECT = (20, 20, 150, 60)   # NEXT 버튼 사각형(좌상단x,y, 우하단x,y)
FONT = cv2.FONT_HERSHEY_SIMPLEX   # UI 텍스트 폰트 지정

# ===== 2차 다항 회귀 유틸 =====
def _design(uvs):                                        # (u,v) 표본을 2차 다항 특징으로 확장
    return np.array([[1,u,v,u*u,u*v,v*v] for (u,v) in uvs], float)

def fit_poly2(uvs, xys):                                 # (u,v)->(x,y) 매핑을 최소제곱으로 학습
    U = _design(uvs)                                     # (N,6) 설계행렬
    X = np.array([x for (x,_) in xys], float)            # 목표 x (N,)
    Y = np.array([y for (_,y) in xys], float)            # 목표 y (N,)
    bx, *_ = np.linalg.lstsq(U, X, rcond=None)           # x계수(6,) 추정
    by, *_ = np.linalg.lstsq(U, Y, rcond=None)           # y계수(6,) 추정
    return bx, by                                        # 계수 튜플 반환

def map_uv_to_xy(u, v, bx, by):                          # 한 점(u,v)을 (x,y)로 변환
    f = np.array([1,u,v,u*u,u*v,v*v], float)             # 특징 벡터(6,)
    return float(f @ bx), float(f @ by)                  # 내적 결과로 (x,y) 산출

# ===== 타일(2/8분할) =====
class Tiles:
    def __init__(self, w, h):                            # 프레임 폭/높이 보관
        self.w, self.h = w, h
        self.set_mode("EIGHT")                           # 기본 모드를 8분할로 시작

    def set_mode(self, mode):                            # 분할 모드 설정(2 혹은 8)
        self.mode = mode
        w, h = self.w, self.h
        self.tiles = []                                  # 타일 경계 리스트 초기화
        if mode == "TWO":                                # 좌/우 2분할
            for i in range(2):
                self.tiles.append((i*w//2, 0, (i+1)*w//2, h))  # i=0 좌, i=1 우
        elif mode == "EIGHT":                            # 4x2 = 8분할
            for i in range(8):
                self.tiles.append(((i%4)*w//4, (i//4)*h//2,    # 열: 0..3, 행: 0..1
                                   (i%4+1)*w//4, (i//4+1)*h//2))
        else:
            raise ValueError(mode)                       # 방어적 프로그래밍

    @staticmethod
    def contains(R, x, y):                               # 점(x,y)이 사각형 R 내부인지
        l,t,r,b = R
        return (l <= x < r) and (t <= y < b)

    def which(self, x, y):                               # (x,y)가 속한 타일 인덱스(없으면 -1)
        for i,R in enumerate(self.tiles):
            if self.contains(R, x, y): return i
        return -1

    def draw(self, img, target=None):                    # 격자와 타일 번호를 그리기
        for i,(l,t,r,b) in enumerate(self.tiles):
            color = (80,80,80) if i!=target else (0,200,255)  # 타깃은 시안색
            thick = 2 if i==target else 1                     # 타깃 테두리 두껍게
            cv2.rectangle(img,(l,t),(r,b),color,thick,cv2.LINE_AA)  # 타일 경계
            cx, cy = (l+r)//2, (t+b)//2
            cv2.putText(img,str(i),(cx-10,cy+5),FONT,0.7,color,2,cv2.LINE_AA)  # 인덱스

# ===== 시선 추정(홍채 평균) =====
class Gaze:
    def __init__(self):                                  # MediaPipe FaceMesh 초기화
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,      # 홍채(iris) 랜드마크 포함
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def close(self): self.mesh.close()                   # 리소스 해제

    def uv(self, bgr):                                   # 입력 BGR 프레임 → (u,v) 시선 좌표
        if MIRROR: bgr = cv2.flip(bgr, 1)                # 셀피 미러(좌우 반전)
        h,w = bgr.shape[:2]                              # 프레임 크기
        res = self.mesh.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))  # RGB로 추론
        if not res.multi_face_landmarks: return None, bgr              # 얼굴 미검출
        lms = res.multi_face_landmarks[0].landmark       # 첫 얼굴의 랜드마크 목록
        IR = [468,469,470,471,472]; IL = [473,474,475,476,477]         # 홍채 인덱스
        ptsR = np.array([(lms[i].x*w, lms[i].y*h) for i in IR], float) # 오른쪽 홍채들
        ptsL = np.array([(lms[i].x*w, lms[i].y*h) for i in IL], float) # 왼쪽 홍채들
        u,v = *np.mean(np.vstack([ptsR,ptsL]),axis=0),   # 양 눈 홍채 평균을 시선 근사로 사용
        return (float(u),float(v)), bgr                  # (u,v)와 표시용 프레임 반환

# ===== 버튼 =====
class Button:
    def __init__(self, rect): self.rect = rect           # 버튼 사각형 보관
    def draw(self, img, label="NEXT"):                   # 버튼 UI 렌더링
        x1,y1,x2,y2 = self.rect
        cv2.rectangle(img,(x1,y1),(x2,y2),(60,60,60),-1,cv2.LINE_AA)   # 배경
        cv2.rectangle(img,(x1,y1),(x2,y2),(230,230,230),2,cv2.LINE_AA) # 테두리
        cv2.putText(img,label,(x1+12,y1+35),FONT,0.7,(250,250,250),2,cv2.LINE_AA)  # 라벨
    def hit(self, x,y):                                   # 좌표(x,y)가 버튼 내부인지
        x1,y1,x2,y2 = self.rect
        return (x1<=x<=x2) and (y1<=y<=y2)

# ===== 모서리용 캘리브 점 좌표 계산 =====
def corner_point_for_tile(tile_rect, tile_idx, inset, W, H):  # 타일의 '모서리' 점 좌표 산출
    """
    tile_rect: (l,t,r,b)   # 타일 사각형
    tile_idx:  0..7        # 타일 인덱스(좌→우, 상→하)
    inset:     테두리에서 안쪽으로 들이는 픽셀(프레임 밖/테두리 겹침 방지)
    규칙:
      - 상단 행(0~3)은 '윗모서리', 하단 행(4~7)은 '아랫모서리'
      - 좌측 2열(0,1,4,5)은 '좌모서리', 우측 2열(2,3,6,7)은 '우모서리'
    """
    l,t,r,b = tile_rect                                      # 좌표 분해
    row = 0 if tile_idx < 4 else 1                           # 상단=0, 하단=1
    col = tile_idx % 4                                       # 열 인덱스 0..3
    if row == 0:                                             # 상단 행 → 윗모서리 계열
        if col <= 1:                                         # 좌측 2열 → 좌상단
            x, y = l + inset, t + inset
        else:                                                # 우측 2열 → 우상단
            x, y = r - inset, t + inset
    else:                                                    # 하단 행 → 아랫모서리 계열
        if col <= 1:                                         # 좌측 2열 → 좌하단
            x, y = l + inset, b - inset
        else:                                                # 우측 2열 → 우하단
            x, y = r - inset, b - inset
    x = int(np.clip(x, 0, W-1))                              # 화면 경계 내로 안전 클램프
    y = int(np.clip(y, 0, H-1))
    return x, y                                              # 모서리 점 좌표 반환

# ===== 메인 =====
def main():
    # 카메라 열기(전면 우선)
    cap = None                                              # 캡처 핸들
    for idx in TRY_CAM_INDEX:                               # 1 → 0 순서로 시도
        c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)            # DirectShow 백엔드 사용
        ok, _ = c.read()                                    # 프레임 읽기 테스트
        if ok: cap = c; print(f"[cam] opened index {idx}"); break  # 성공 시 사용
        c.release()                                         # 실패한 핸들은 닫기
    if cap is None: raise RuntimeError("Camera open failed")# 둘 다 실패하면 예외

    ok, frame = cap.read()                                  # 첫 프레임 확보
    H, W = frame.shape[:2]                                  # 프레임 높이/너비
    tiles = Tiles(W,H)                                      # 타일 레이아웃 준비
    gaze  = Gaze()                                          # 시선 추정기 준비
    btn   = Button(BUTTON_RECT)                             # NEXT 버튼 객체

    # ★ 점 크기/인셋: 해상도에 비례해서 자동 설정(더 작게)
    DOT_R   = max(6, min(W, H)//140)                        # 점 반경(작게: 고정 6~)
    INSET_P = max(8, min(W, H)//80)                         # 모서리에서 안쪽으로 들이기

    # 상태/변수
    state = "PREPARE"                                       # 초기 상태: 준비
    bx = by = None                                          # 보정계수(캘리브 후 채워짐)
    prev_uv = None                                          # EMA 누적 시선 좌표
    t0 = time.time()                                        # 세션 시작 시각
    frame_logs = []                                         # 프레임 로그 누적 리스트

    prepare_start = int((time.time()-t0)*1000)              # 준비 시작 ms

    # 캘리브 상태 변수
    calib_idx   = 0                                         # 현재 점 인덱스(0..7)
    calib_start = None                                      # 현재 점 시작 시각(ms)
    uv_samples, xy_samples = [], []                         # 회귀 학습 표본

    # 과제 공통
    target = None; on_since = None                          # 목표 타일, 진입 시각
    trial  = 0                                              # 현재 반복 횟수

    # 마우스 콜백
    next_request = {"go": False}                            # NEXT 클릭 플래그
    def on_mouse(event,x,y,flags,param):                    # 마우스 이벤트 핸들러
        if event==cv2.EVENT_LBUTTONDOWN and btn.hit(x,y):   # 좌클릭 & 버튼영역이면
            next_request["go"] = True                       # 진행 요청

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)            # 리사이즈 가능한 창 생성
    cv2.setMouseCallback(WIN_NAME, on_mouse)                # 콜백 등록
    cv2.resizeWindow(WIN_NAME, W, H)                        # 프레임 크기에 맞춤

    while True:                                             # 메인 루프
        ok, frame = cap.read()                              # 프레임 캡처
        if not ok: break                                    # 실패 시 종료

        uv, vis = gaze.uv(frame)                            # (u,v) 추정 + 표시용 프레임
        if uv is not None:                                  # 검출 성공 시
            if prev_uv is None: prev_uv = uv                # 초기화
            else:
                prev_uv = (EMA_ALPHA*prev_uv[0]+(1-EMA_ALPHA)*uv[0],  # EMA 적용(x)
                           EMA_ALPHA*prev_uv[1]+(1-EMA_ALPHA)*uv[1])  # EMA 적용(y)
            cv2.circle(vis,(int(prev_uv[0]),int(prev_uv[1])),5,(0,255,0),-1,cv2.LINE_AA)  # 시선점
        now_ms = int((time.time()-t0)*1000)                 # 경과 시간 ms

        gx=gy=None; cur_tile=-1; dwell=0; on_target=0       # 공통 계산 변수 초기화
        tgt = target if state in ("TASK_TWO","TASK_EIGHT") else -1  # 목표 타일(없으면 -1)

        # ---- 준비 3초 ----
        if state == "PREPARE":
            tiles.draw(vis)                                 # 격자만 표시
            remain = max(0, REST_MS - (now_ms - prepare_start))     # 남은 준비 ms
            sec = int(np.ceil(remain/1000))                 # 남은 초(올림)
            cv2.putText(vis, f"Get ready... {sec}",         # 카운트다운 텍스트
                        (W//2-120, 60), FONT, 1.0, (255,255,255), 2, cv2.LINE_AA)
            ratio = 1.0 - remain/REST_MS                    # 진행비율 0→1
            bw = int(ratio * (W*0.5))                       # 진행 바 폭
            cv2.rectangle(vis,(20,80),(20+bw,100),(0,200,255),-1,cv2.LINE_AA)           # 채움
            cv2.rectangle(vis,(20,80),(20+int(W*0.5),100),(80,80,80),2,cv2.LINE_AA)     # 외곽
            if remain <= 0:                                 # 준비 끝 → 캘리브 시작
                state = "CALIB"
                calib_idx = 0
                calib_start = now_ms
                uv_samples.clear(); xy_samples.clear()      # 표본 초기화

        # ---- 캘리브레이션 (모서리 점) ----
        elif state=="CALIB":
            tiles.set_mode("EIGHT")                         # 8분할 모드(가이드)
            tile_rect = tiles.tiles[calib_idx]              # 현재 타일 사각형
            cx, cy = corner_point_for_tile(tile_rect, calib_idx, INSET_P, W, H)  # 모서리점

            tiles.draw(vis)                                 # 격자
            cv2.circle(vis,(cx,cy),DOT_R+2,(40,40,40),-1,cv2.LINE_AA)  # 얇은 외곽
            cv2.circle(vis,(cx,cy),DOT_R,(0,0,255),-1,cv2.LINE_AA)     # 작은 빨간 점
            cv2.putText(vis,f"Calibration {calib_idx+1}/8 - look at corner dot",       # 안내
                        (W//2-260,40),FONT,0.7,(0,0,255),2,cv2.LINE_AA)

            elapsed = now_ms - calib_start                  # 이 점에서 경과시간
            if elapsed >= GRACE_MS and prev_uv is not None: # 초기 0.35초 제외
                uv_samples.append(prev_uv)                  # (u,v) 표본 누적
                xy_samples.append((cx,cy))                  # 정답 (x,y) 누적

            if elapsed >= CALIB_DOT_MS:                     # 2초 지나면 다음 점
                calib_idx += 1
                calib_start = now_ms

            if calib_idx >= 8:                              # 8개 완료 → 회귀 적합
                if len(uv_samples) >= 6:                    # 최소 표본 수 검사
                    bx,by = fit_poly2(uv_samples, xy_samples)  # 보정계수 계산
                    state = "WAIT_NEXT"                     # NEXT 대기 상태로
                else:                                       # 표본 부족 → 재시작 안내
                    cv2.putText(vis,"Calibration FAILED - press n to retry",
                                (40,80),FONT,0.7,(0,0,255),2,cv2.LINE_AA)
                    if (cv2.waitKey(1)&0xFF)==ord('n'):     # n키로 초기화
                        calib_idx=0; calib_start=now_ms; uv_samples.clear(); xy_samples.clear()

        # ---- NEXT 대기 ----
        elif state=="WAIT_NEXT":
            tiles.draw(vis); btn.draw(vis,"NEXT")           # 버튼 렌더링
            cv2.putText(vis,"Calibration DONE - Press NEXT (or 'n')",  # 가이드
                        (BUTTON_RECT[2]+20, 48), FONT, 0.7, (255,255,255),2, cv2.LINE_AA)
            k = cv2.waitKey(1)&0xFF                         # 키 입력 읽기
            if next_request["go"] or k==ord('n'):           # 클릭 또는 'n' 입력
                state="TASK_TWO"; tiles.set_mode("TWO")     # 2분할 과제 시작
                trial=0; target=random.choice([0,1]); on_since=None    # 첫 타깃 랜덤

        # ---- 2분할 과제 ----
        elif state=="TASK_TWO":
            tiles.set_mode("TWO")                           # 2분할 모드
            tiles.draw(vis, target)                         # 타깃 강조
            cv2.putText(vis,f"2-split Trial {trial+1}/{TWO_TRIALS}",   # 진행 표시
                        (20,H-18),FONT,0.7,(255,255,255),2,cv2.LINE_AA)
            if (bx is not None) and (prev_uv is not None):  # 보정/시선이 유효하면
                x,y = map_uv_to_xy(prev_uv[0],prev_uv[1],bx,by)        # 보정 좌표
                gx,gy = int(np.clip(x,0,W-1)), int(np.clip(y,0,H-1))   # 화면 경계 클램프
                cv2.circle(vis,(gx,gy),6,(255,0,0),-1,cv2.LINE_AA)     # 보정 시선점
                cur_tile = tiles.which(gx,gy)                          # 현재 타일 판정
                if cur_tile==target:                                   # 목표 위라면
                    if on_since is None: on_since = now_ms             # 진입 시각 기록
                    dwell = now_ms - on_since; on_target = 1           # 연속 응시 ms
                else:
                    on_since=None; dwell=0                             # 벗어나면 리셋
                ratio = min(1.0, dwell/DWELL_MS)                       # 게이지 비율
                bw = int(ratio * (W*0.5))                              # 게이지 폭
                cv2.rectangle(vis,(20,80),(20+bw,100),(0,200,255),-1,cv2.LINE_AA)      # 게이지 채움
                cv2.rectangle(vis,(20,80),(20+int(W*0.5),100),(80,80,80),2,cv2.LINE_AA)# 테두리
                if dwell >= DWELL_MS:                                  # 성공 조건
                    trial += 1; target = 1-target; on_since=None; dwell=0  # 다음 타깃으로
                    if trial >= TWO_TRIALS:                            # 3회 완료 → 8분할
                        state="TASK_EIGHT"; tiles.set_mode("EIGHT")
                        trial=0; target=random.randrange(8); on_since=None

        # ---- 8분할 과제 ----
        elif state=="TASK_EIGHT":
            tiles.set_mode("EIGHT"); tiles.draw(vis, target)           # 8분할 + 타깃 강조
            cv2.putText(vis,f"8-split Trial {trial+1}/{EIGHT_TRIALS}", # 진행 표시
                        (20,H-18),FONT,0.7,(255,255,255),2,cv2.LINE_AA)
            if (bx is not None) and (prev_uv is not None):             # 보정/시선 유효
                x,y = map_uv_to_xy(prev_uv[0],prev_uv[1],bx,by)
                gx,gy = int(np.clip(x,0,W-1)), int(np.clip(y,0,H-1))
                cv2.circle(vis,(gx,gy),6,(255,0,0),-1,cv2.LINE_AA)
                cur_tile = tiles.which(gx,gy)
                if cur_tile==target:
                    if on_since is None: on_since = now_ms
                    dwell = now_ms - on_since; on_target=1
                else:
                    on_since=None; dwell=0
                ratio = min(1.0, dwell/DWELL_MS)
                bw = int(ratio * (W*0.5))
                cv2.rectangle(vis,(20,80),(20+bw,100),(0,200,255),-1,cv2.LINE_AA)
                cv2.rectangle(vis,(20,80),(20+int(W*0.5),100),(80,80,80),2,cv2.LINE_AA)
                if dwell >= DWELL_MS:                                   # 성공 시
                    trial += 1
                    nxt = random.randrange(8)                            # 다음 타깃 랜덤
                    while nxt==target: nxt = random.randrange(8)         # 같은 타일 회피
                    target = nxt; on_since=None; dwell=0
                    if trial >= EIGHT_TRIALS:                            # 5회 완료
                        state="DONE"                                     # 종료 상태로

        # ---- 완료 화면 ----
        elif state=="DONE":
            tiles.draw(vis)                                             # 격자 표시
            cv2.putText(vis,"All tasks finished. Press 's' to save CSV, 'q' to quit.",
                        (40,60),FONT,0.7,(255,255,255),2,cv2.LINE_AA)   # 저장/종료 안내

        # ---- 프레임 로그(항상 기록) ----
        ux,uy = (prev_uv if prev_uv is not None else (np.nan,np.nan))   # 원시 시선(u,v)
        gx_out = gx if gx is not None else np.nan                       # 보정 x
        gy_out = gy if gy is not None else np.nan                       # 보정 y
        frame_logs.append({                                             # 한 프레임 로그 dict
            "time_ms": now_ms, "state": state,
            "ux": ux, "uy": uy, "gx": gx_out, "gy": gy_out,
            "tile": cur_tile, "target_tile": tgt,
            "on_target": on_target, "dwell_ms": dwell
        })

        # ---- 입력/표시 ----
        cv2.imshow(WIN_NAME, vis)                                       # 화면 갱신
        k = cv2.waitKey(1)&0xFF                                         # 키 입력
        if k==ord('q'): break                                           # q: 즉시 종료
        if k==ord('s'):                                                 # s: CSV 저장
            ts = int(time.time())
            pd.DataFrame(frame_logs).to_csv(f"frames_{ts}.csv", index=False)
            print(f"[saved] frames_{ts}.csv")
        if k==ord('n') and state=="WAIT_NEXT":                          # n: NEXT 대체
            state="TASK_TWO"; tiles.set_mode("TWO")
            trial=0; target=random.choice([0,1]); on_since=None

    # 종료
    gaze.close(); cap.release(); cv2.destroyAllWindows()                # 리소스 정리
    # 자동 저장을 원하면 주석 해제
    # ts = int(time.time()); pd.DataFrame(frame_logs).to_csv(f"frames_{ts}.csv", index=False)

if __name__ == "__main__":  # 모듈로 임포트된 게 아니고 직접 실행될 때
    main()                  # 메인 함수 호출
