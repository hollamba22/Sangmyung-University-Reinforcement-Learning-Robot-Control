import gymnasium as gym
from stable_baselines3 import SAC
import os
import pickle  # <--- 🥒 피클 라이브러리 추가
from t1_juggler_env import T1ShootingEnv

def main():
    # -------------------------------------------------
    # 1. 저장 경로 설정
    # "_3_standing_master" 폴더에 저장합니다.
    # -------------------------------------------------
    log_dir = "./logs/sac_standing_master"
    models_dir = "./models/sac_standing_master"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # 2. 환경 생성 (XML 파일 경로 확인!)
    # t1_juggler_env.py는 "상체 얼음" 코드가 있는 상태여야 합니다!
    env = T1ShootingEnv(xml_file='booster_t1/t1.xml', render_mode=None) 

    # 3. ★ 가장 잘 된 모델 불러오기 ★
    # 아까 65만번(또는 가장 최신) 모델 경로를 여기에 적으세요.
    # 경로가 맞는지 꼭 확인하세요!
    load_path = "./models/sac_final_env_2/t1_sac_650000.zip" 
    
    # 파일 존재 여부 확인
    if not os.path.exists(load_path):
        print(f"❌ 오류: 불러올 모델 파일이 없습니다! 경로를 확인하세요: {load_path}")
        return

    print(f"🔄 모델 로드 중: {load_path}")
    # 맥북 CPU 모드로 로드
    model = SAC.load(load_path, env=env, device="cpu", tensorboard_log=log_dir)

    print("🚀 서기 마스터를 향해! 추가 50만 번 학습 시작!")
    
    # 4. 추가 학습 루프 (5만 * 10번 = 50만 번)
    TIMESTEPS = 50000 
    for i in range(1, 11): 
        model.learn(total_timesteps=TIMESTEPS, log_interval=10, reset_num_timesteps=False, tb_log_name="SAC_Standing_Master")
        
        # 파일명 생성
        current_steps = TIMESTEPS * i
        base_name = f"{models_dir}/t1_sac_master_{current_steps}"
        
        # [저장 1] 기본 .zip 저장 (학습 재개용 - 필수!)
        model.save(base_name + ".zip")
        
        # [저장 2] 요청하신 .pkl 저장 (정책 네트워크만 추출)
        # 나중에 model.policy만 따로 떼어서 쓰고 싶을 때 유용합니다.
        pkl_path = base_name + ".pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(model.policy, f)
        
        print(f"💾 저장 완료: {base_name}.zip 및 .pkl")

    env.close()
    print("🎉 학습 종료! 서기 마스터 완료!")

if __name__ == '__main__':
    main()