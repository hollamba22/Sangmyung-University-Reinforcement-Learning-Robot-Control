import gymnasium as gym
from stable_baselines3 import SAC
from t1_juggler_env import T1ShootingEnv
import os

def main():
    # ==========================================
    # 👇 여기에 실행하고 싶은 모델 파일 경로를 직접 적으세요!
    # 예: "./models/t1_sac_50000.zip"
    # ==========================================
    model_path = "./models/sac_final_env/t1_sac_700000.zip" 

    # 파일이 진짜 있는지 확인
    if not os.path.exists(model_path):
        print(f"❌ 오류: 파일을 찾을 수 없습니다! 경로를 확인해주세요: {model_path}")
        return

    print(f"🎥 모델을 불러옵니다: {model_path}")
    print("-------------------------------------------------")

    # 1. 환경 생성 (Human 모드 = 화면에 보여줌)
    env = T1ShootingEnv(xml_file='booster_t1/t1.xml', render_mode="human")

    # 2. 모델 로드
    model = SAC.load(model_path)

    obs, _ = env.reset()

    print("🚀 로봇 행동 개시! (종료하려면 창을 끄거나 터미널에서 Ctrl+C)")

    # 3. 시뮬레이션 반복
    for i in range(5000): # 5000 프레임 동안 재생
        # deterministic=True: 학습한 대로만 행동 (랜덤 탐험 X)
        action, _states = model.predict(obs, deterministic=True)
        
        obs, reward, done, truncated, info = env.step(action)
        
        # 만약 넘어지면(done) 다시 일으켜 세움
        if done:
            print(f"💥 {i}프레임: 넘어짐 (Reset)")
            obs, _ = env.reset()

    env.close()

if __name__ == '__main__':
    main()