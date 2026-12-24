#!/usr/bin/env bash
# Probe every model, each in its own conda environment, then build all tables.
# Environment names follow docs/per_model_envs.md; override with ENV_<MODEL>=name.
set -euo pipefail
cd "$(dirname "$0")/.."

for model in chronos kairos moirai1 moirai2 timesfm tirex visionts scratch_cnn scratch_transformer stat; do
  case $model in
    scratch_*|stat) default=tsfmaudit ;;
    *) default=tsfm-$model ;;
  esac
  var=ENV_${model^^}
  conda run --no-capture-output -n "${!var:-$default}" python run_probe.py --model "$model"
done

for suite in main representation feature_family; do
  conda run --no-capture-output -n "${ENV_AUDIT:-tsfmaudit}" python run_audit.py --suite "$suite"
done
