# Sangmyung University Reinforcement Learning Robot Control

Archive of the Booster T1 robot-control team research project completed for a reinforcement learning course at Sangmyung University (2025, second semester).

The surviving project includes MuJoCo robot assets and environment code, Stable-Baselines3 PPO/SAC checkpoints, training logs, research reports, and original experiment recordings. Team members named in the reports: Kim Minhyeok, Kim Seungwoo, and Kim Taejung.

## Contents

- `t1_juggler_env.py`, `train.py`, `test.py`, `load_test.py`: original environment, training, and playback source.
- `booster_t1/`: robot XML and mesh assets.
- `models/`, root model ZIP files: saved policies and checkpoints.
- `logs/`: surviving experiment logs.
- `documents/reports/`: original project reports and analysis.
- `videos/original/`: 23 original screen recordings and one reference paper.
- `provenance/source-manifest.json`: original paths, sizes, and SHA-256 hashes; duplicate sources map to a single archived file.
- `provenance/original-history.bundle`: original local Git history, preserved separately from the new archive history.
- `provenance/unavailable-sources.json`: three OneDrive-only presentation/analysis files that could not be read locally and still need retrieval.

## Running the preserved source

Use an isolated Python environment compatible with the original pinned dependencies in `requirements.txt`. From the repository root:

```sh
pip install -r requirements.txt
python test.py
# Additional SAC training (updates model/log files):
python train.py
```

`test.py` selects `models/sac_final_env/t1_sac_700000.zip`. `train.py` resumes `models/sac_final_env_2/t1_sac_650000.zip` for ten additional 50,000-step blocks. Both load `booster_t1/t1.xml`.

This is an archival import. The training and rendering workflows have not been executed as part of the import. Historical model settings and current source may differ; preserved checkpoints alone do not establish a controlled comparison between algorithms.

## Archival notes

Collected on 2026-12-01 from two local project copies and the course's team-project and robot-recording folders in Google Drive. Every successfully collected source file was checked against its archived SHA-256 hash. Generated Python bytecode and `.DS_Store` files were omitted. Original Git metadata is represented by the history bundle. The unrelated Unity `Reinforce` project and general course assignments were not included.

No new license is granted for the original project or third-party robot assets.
