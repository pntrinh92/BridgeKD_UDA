# Obtained from: https://github.com/lhoyer/DAFormer
# Modifications: Add HR, LR, and attention visualization
# ---------------------------------------------------------------
# Copyright (c) 2021-2022 ETH Zurich, Lukas Hoyer. All rights reserved.
# Licensed under the Apache License, Version 2.0
# ---------------------------------------------------------------

#!/bin/bash

TEST_ROOT=$1
if [ -z "${TEST_ROOT}" ]; then
  echo "Usage: bash test.sh <work_dirs/experiment_folder>"
  exit 1
fi
RUN_NAME=$(basename "${TEST_ROOT}")
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}"
CONFIG_FILE=$(python tools/resolve_test_config.py "${TEST_ROOT}")
CHECKPOINT_FILE="${TEST_ROOT}/iter_80000.pth"
SHOW_DIR="${TEST_ROOT}/preds"
if [ ! -d "${TEST_ROOT}" ]; then
  echo "Error: directory not found: ${TEST_ROOT}"
  exit 1
fi
if [ ! -f "${CONFIG_FILE}" ]; then
  echo "Error: config not found: ${CONFIG_FILE}"
  exit 1
fi
if [ ! -f "${CHECKPOINT_FILE}" ]; then
  echo "Error: checkpoint not found: ${CHECKPOINT_FILE}"
  echo "Try iter_40000.pth or latest.pth if training used fewer iterations."
  exit 1
fi
echo 'Config File:' "${CONFIG_FILE}"
echo 'Checkpoint File:' "${CHECKPOINT_FILE}"
echo 'Predictions Output Directory:' "${SHOW_DIR}"
python -m tools.test "${CONFIG_FILE}" "${CHECKPOINT_FILE}" --eval mIoU --show-dir "${SHOW_DIR}" --opacity 1

# Uncomment the following lines to visualize the LR predictions,
# HR predictions, or scale attentions of HRDA:
#python -m tools.test ${CONFIG_FILE} ${CHECKPOINT_FILE} --show-dir ${SHOW_DIR}_LR --opacity 1 --hrda-out LR
#python -m tools.test ${CONFIG_FILE} ${CHECKPOINT_FILE} --show-dir ${SHOW_DIR}_HR --opacity 1 --hrda-out HR
#python -m tools.test ${CONFIG_FILE} ${CHECKPOINT_FILE} --show-dir ${SHOW_DIR}_ATT --opacity 1 --hrda-out ATT
