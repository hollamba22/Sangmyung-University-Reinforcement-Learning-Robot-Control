import numpy as np
import gymnasium as gym
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import os

class T1ShootingEnv(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],
        "render_fps": 200, # 물리 엔진 속도와 맞춤
    }

    def __init__(self, xml_file='t1.xml', render_mode=None):
        utils.EzPickle.__init__(self, xml_file, render_mode)
        
        current_dir = os.path.dirname(os.path.abspath(__file__))
        xml_path = os.path.join(current_dir, xml_file)

        # 관측 공간 (65차원)
        observation_space = Box(low=-np.inf, high=np.inf, shape=(65,), dtype=np.float64)
        
        MujocoEnv.__init__(self, model_path=xml_path, frame_skip=5, observation_space=observation_space, default_camera_config=None, render_mode=render_mode)

    def step(self, action):
        # ---------------------------------------------------------
        # 🧊 [상체 얼음 모드 적용]
        # 신경망이 무슨 값을 내놓든, 상체(머리~허리)는 강제로 0(차렷)으로 고정합니다.
        # 인덱스 0~10: 머리(2) + 팔(8) + 허리(1) = 총 11개 관절 고정
        # 인덱스 11~22: 다리(12)는 신경망이 조종함
        # ---------------------------------------------------------
        action[:11] = 0.0 

        # 1. 시뮬레이션 진행
        self.do_simulation(action, self.frame_skip)
        
        # 2. 상태 관측
        observation = self._get_obs()
        
        # 3. 정보 가져오기
        trunk_pos = self.data.body("Trunk").xpos
        
        # --- [보상 함수: 생존 집중 모드] ---
        
        # (A) 생존 여부 확인
        # 키가 0.5m ~ 1.2m 사이면 생존
        is_healthy = 0.5 < trunk_pos[2] < 1.2
        
        rewards = 0.0
        
        if is_healthy:
            # (B) 생존 보상 (기본급)
            rewards += 5.0
            
            # (C) 자세 보너스 (똑바로 서기)
            # 키가 0.8m 이상이면 추가 점수
            if trunk_pos[2] > 0.8:
                rewards += 1.0
                
            # (D) [추가] 정지 상태 보너스 (가만히 있기)
            # 관절이 덜 움직이면(안 떨면) 추가 점수 -> 묵직하게 만듦
            joint_vel = np.square(self.data.qvel).sum()
            if joint_vel < 1.0:
                rewards += 1.0

        # (E) 에너지 페널티 (강력하게)
        # 불필요한 힘 낭비 방지
        ctrl_cost = 0.05 * np.square(action).sum()
        rewards -= ctrl_cost
        
        # 4. 종료 조건
        terminated = not is_healthy 

        if self.render_mode == "human":
            self.render()

        return observation, rewards, terminated, False, {}

    def _get_obs(self):
        obs = np.concatenate([self.data.qpos.flat, self.data.qvel.flat])
        
        # 차원 맞추기 (Padding)
        if len(obs) < 65:
            obs = np.concatenate([obs, np.zeros(65 - len(obs))])
        elif len(obs) > 65:
            obs = obs[:65]
            
        return obs

    def reset_model(self):
        # 초기 위치(공중)에서 시작
        qpos = self.init_qpos.copy()
        qvel = self.init_qvel.copy()
        
        # 랜덤 노이즈 추가
        qpos += self.np_random.uniform(low=-0.005, high=0.005, size=self.model.nq)
        qvel += self.np_random.uniform(low=-0.005, high=0.005, size=self.model.nv)
        
        self.set_state(qpos, qvel)
        return self._get_obs()