"""
수어 → 문자 변환기 (MediaPipe 랜드마크 인덱스 기반)

설치:  pip install opencv-python mediapipe numpy pillow
실행:  python sign_to_text.py

키 조작
  SPACE : 띄어쓰기      BACKSPACE : 한 단어 지우기   C : 전체 삭제
  S     : 현재 손 모양 학습 저장 (터미널에 뜻 입력)
  I     : 랜드마크 인덱스 번호 표시 켜기/끄기
  Q/ESC : 종료
"""
import json, math, os, platform, sys
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont

# ===== 랜드마크 인덱스 =====
# 0 WRIST | 1~4 THUMB | 5~8 INDEX | 9~12 MIDDLE | 13~16 RING | 17~20 PINKY
FINGERS = [  # (이름, MCP, PIP, TIP)
    ("엄지", 2, 3, 4), ("검지", 5, 6, 8), ("중지", 9, 10, 12),
    ("약지", 13, 14, 16), ("소지", 17, 18, 20),
]
SAMPLE_FILE = "ksl_samples.json"
HOLD = 25          # 같은 결과가 이 프레임 수만큼 유지되면 확정
KNN_THRESH = 1.1   # 학습 동작 매칭 거리 임계값


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_state(lm):
    """손가락 펴짐 여부 [엄지, 검지, 중지, 약지, 소지]"""
    st = [dist(lm[4], lm[17]) > dist(lm[3], lm[17]) * 1.05
          and dist(lm[4], lm[5]) > dist(lm[3], lm[5])]
    for _, _, pip, tip in FINGERS[1:]:
        st.append(dist(lm[tip], lm[0]) > dist(lm[pip], lm[0]) * 1.05)
    return st


def is_ok(lm, st):
    s = dist(lm[0], lm[9])
    return dist(lm[4], lm[8]) < s * 0.25 and st[2] and st[3] and st[4]


thumb_up = lambda lm: lm[4].y < lm[3].y < lm[2].y and lm[4].y < lm[5].y
thumb_down = lambda lm: lm[4].y > lm[3].y > lm[2].y and lm[4].y > lm[5].y

BASE = [  # (패턴, 조건, 뜻)
    ("10001", None, "전화"), ("11001", None, "사랑해요"),
    ("11111", None, "안녕하세요"), ("00000", None, "네"),
    ("01000", None, "하나"), ("01100", None, "둘"),
    ("01110", None, "셋"), ("01111", None, "넷"),
    ("01001", None, "최고예요"), ("00001", None, "약속"),
    ("11000", None, "나"),
    ("10000", thumb_up, "좋아요"), ("10000", thumb_down, "싫어요"),
]


# ===== 학습(kNN) =====
def to_vec(lm):
    s = dist(lm[0], lm[9]) or 1.0
    return np.array([[(p.x - lm[0].x) / s, (p.y - lm[0].y) / s] for p in lm]).flatten()


def load_samples():
    if os.path.exists(SAMPLE_FILE):
        with open(SAMPLE_FILE, encoding="utf-8") as f:
            return [(d["label"], np.array(d["v"])) for d in json.load(f)]
    return []


def save_samples(samples):
    with open(SAMPLE_FILE, "w", encoding="utf-8") as f:
        json.dump([{"label": l, "v": v.tolist()} for l, v in samples], f, ensure_ascii=False)


def knn(lm, samples):
    if not samples:
        return None
    v = to_vec(lm)
    label, d = min(((l, np.linalg.norm(v - sv)) for l, sv in samples), key=lambda x: x[1])
    return label if d < KNN_THRESH else None


def classify(lm, samples):
    st = finger_state(lm)
    learned = knn(lm, samples)
    if learned:
        return learned, st
    if is_ok(lm, st):
        return "괜찮아요", st
    key = "".join("1" if x else "0" for x in st)
    for pat, cond, word in BASE:
        if pat == key and (cond is None or cond(lm)):
            return word, st
    return None, st


# ===== 한글 텍스트 그리기 (cv2.putText는 한글 미지원) =====
def find_font():
    cands = {
        "Windows": ["C:/Windows/Fonts/malgun.ttf"],
        "Darwin": ["/System/Library/Fonts/AppleSDGothicNeo.ttc",
                   "/Library/Fonts/AppleGothic.ttf"],
        "Linux": ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
                  "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"],
    }.get(platform.system(), [])
    for p in cands:
        if os.path.exists(p):
            return p
    return None


FONT_PATH = find_font()


def font(size):
    return ImageFont.truetype(FONT_PATH, size) if FONT_PATH else ImageFont.load_default()


def put_text(img, text, xy, size=32, color=(255, 255, 255)):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(xy, text, font=font(size), fill=color)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def main():
    samples = load_samples()
    words, cand, count, locked, show_idx = [], None, 0, False, True
    mp_hands, mp_draw = mp.solutions.hands, mp.solutions.drawing_utils
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("카메라를 열 수 없습니다.")

    with mp_hands.Hands(max_num_hands=1, model_complexity=1,
                        min_detection_confidence=0.7, min_tracking_confidence=0.6) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # 거울 모드
            h, w = frame.shape[:2]
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            word, st, lm = None, [False] * 5, None

            if res.multi_hand_landmarks:
                hl = res.multi_hand_landmarks[0]
                lm = hl.landmark
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
                if show_idx:
                    for i, p in enumerate(lm):
                        cv2.putText(frame, str(i), (int(p.x * w) + 5, int(p.y * h) - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                word, st = classify(lm, samples)

            # 유지 시간 판정
            if word is None:
                cand, count, locked = None, 0, False
            else:
                if word != cand:
                    cand, count, locked = word, 0, False
                if not locked:
                    count += 1
                    if count >= HOLD:
                        if words and words[-1] != " ":
                            words.append(" ")
                        words.append(word)
                        locked = True

            # UI
            cv2.rectangle(frame, (0, h - 110), (w, h), (30, 20, 15), -1)
            bar = int(w * min(count, HOLD) / HOLD) if word and not locked else (w if locked else 0)
            cv2.rectangle(frame, (0, h - 110), (bar, h - 104), (165, 209, 79), -1)
            names = "".join(f"{n[0]}{'●' if s else '○'} " for (n, *_), s in zip(FINGERS, st))
            frame = put_text(frame, f"인식: {word or '…'}    {names}", (12, 10), 28, (165, 255, 120))
            frame = put_text(frame, "".join(words)[-40:] or "(손동작을 1초간 유지하세요)",
                             (12, h - 95), 34)
            frame = put_text(frame, "SPACE 띄어쓰기 | BS 지우기 | C 삭제 | S 학습 | I 번호 | Q 종료",
                             (12, h - 38), 18, (190, 190, 190))

            cv2.imshow("수어 → 문자", frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            elif k == 32:
                words.append(" ")
            elif k == 8:
                while words and words[-1] == " ":
                    words.pop()
                if words:
                    words.pop()
            elif k == ord("c"):
                words.clear()
            elif k == ord("i"):
                show_idx = not show_idx
            elif k == ord("s"):
                if lm is None:
                    print("손이 인식되지 않았습니다.")
                else:
                    label = input("저장할 뜻 입력: ").strip()
                    if label:
                        samples.append((label, to_vec(lm)))
                        save_samples(samples)
                        print(f"'{label}' 저장 완료 (총 {len(samples)}개)")

    cap.release()
    cv2.destroyAllWindows()
    print("최종 문장:", "".join(words))


if __name__ == "__main__":
    main()
