# LIBERO-PRO Swap

LIBERO-PRO Swap exchanges the positions of objects in the four LIBERO suites (Spatial, Object, Goal and Long) while the
instruction stays the same, so a policy that memorised where objects lie replays its training trajectory toward the old
position. Each suite has 10 tasks with 50 initial states per task, 2,000 episodes in total. Both policies are evaluated on the
same scenes.

| Policy | Method | Spatial | Object | Goal | Long | Overall |
|---|---|---:|---:|---:|---:|---:|
| π0.5-LIBERO | Base | 50.0% | 17.8% | 34.4% | 5.2% | 26.9% |
| | ContrastFlow | **56.0%** | **24.0%** | **40.6%** | **11.8%** | **33.1%** |
| Cosmos3-Nano-Policy-LIBERO-All-5K | Base | 41.0% | 12.4% | 19.6% | 3.4% | 19.1% |
| | ContrastFlow | **45.2%** | **23.4%** | **23.2%** | **3.8%** | **23.9%** |

These success rates are from Table 1.

## Simulator setup

Install LIBERO-PRO and the simulator packages in the environment that runs the simulator client (the openpi environment for
π0.5, the client environment for Cosmos3):

```bash
git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git
cd LIBERO-PRO && git checkout 13613f0cc90e3869b157d34f7a88e7d6041cd423
uv pip install mujoco==2.3.7 robosuite==1.4.1 bddl==1.0.1 robomimic==0.3.0 gym==0.26.2 egl-probe==1.0.2 \
    pyopengl==3.1.9 easydict==1.13 hydra-core==1.3.2 einops==0.8.1 thop==0.1.1.post2209072238 \
    opencv-python==4.11.0.86 future==1.0.0 matplotlib==3.10.3 imageio==2.37.0 wandb==0.19.11
export PYTHONPATH=/path/to/LIBERO-PRO:/path/to/ContrastFlow:$PYTHONPATH
```

These are the versions of the paper's π0.5 run; LIBERO-PRO's own `requirements.txt` pins older ones that do not install next to
openpi. If anything else is missing, install the pinned version from [`env/requirements-freeze.txt`](../../env/requirements-freeze.txt).

The four swap suites' scene files (BDDL and init states) ship in [`third_party/liberopro_swap/`](../../third_party/liberopro_swap).
They are byte-identical to the official LIBERO-Pro release on Hugging Face (`zhouxueyang/LIBERO-Pro`). The scripts point LIBERO
at them, so nothing else needs to be downloaded.

## Running

- π0.5: [π0.5 guide](../pi05/README.md#running-libero-pro)
- Cosmos3: [Cosmos3 guide](../cosmos3/README.md#simulator-clients)
