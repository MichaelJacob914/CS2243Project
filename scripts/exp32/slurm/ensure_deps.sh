# exp32 extra code (sourced after env.sh, inside a job; idempotent). Everything --no-deps into PYLIB or pinned clones.
#  - OpenAI CLIP: imported by ImageReward's models package.
#  - timm 0.6.13: ImageReward's BLIP ViT (its pinned requirement; timm.models.hub / helpers / registry layout).
#  - openai/guided-diffusion @ 22e0df8 (ADM): its setup.py builds an empty wheel, so the source is cloned and put on
#    PYTHONPATH (env.sh) instead of pip-installed.
[ -d $E32/pylib/clip ] || $PY -m pip install -q --no-deps --target $E32/pylib git+https://github.com/openai/CLIP.git
[ -d $E32/pylib/timm ] || $PY -m pip install -q --no-deps --target $E32/pylib timm==0.6.13
GD=$E32/src/guided-diffusion
if [ ! -d $GD/guided_diffusion ]; then
  git clone -q https://github.com/openai/guided-diffusion.git $GD
  git -C $GD checkout -q 22e0df8183507e13a7813f8d38d51b072ca1e67c
fi
