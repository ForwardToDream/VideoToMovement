#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TP_DIR="${ROOT_DIR}/reference/third_party"
BACKUP_DIR="${ROOT_DIR}/reference/.git-metadata-backup"

export GIT_TERMINAL_PROMPT=0

CLONED=()
MIGRATED=()
SKIPPED=()
FAILED=()

clone_into_place() (
  local url="$1"
  local dest="$2"
  local allow_lfs="$3"
  local category_dir="${dest%/*}"
  local staging_dir staged_repo

  mkdir -p "${category_dir}" || exit 1
  staging_dir="$(mktemp -d "${category_dir}/.${dest##*/}.XXXXXX")" || exit 1
  trap 'rm -rf -- "${staging_dir}"' EXIT
  staged_repo="${staging_dir}/${dest##*/}"

  if [ "${allow_lfs}" = "1" ]; then
    if ! git clone --depth 1 "${url}" "${staged_repo}"; then
      rm -rf -- "${staged_repo}"
      echo "[RETRY] ${dest##*/} with GIT_LFS_SKIP_SMUDGE=1"
      GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 "${url}" "${staged_repo}" || exit 1
    fi
  else
    GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 "${url}" "${staged_repo}" || exit 1
  fi

  python3 "${SCRIPT_DIR}/export_snapshot.py" "${staged_repo}" "${url}" --staged || exit 1
  mv -n -- "${staged_repo}" "${category_dir}/" && [ ! -e "${staged_repo}" ]
)

is_snapshot() {
  local dest="$1"
  local url="$2"
  local marker="${dest}/.upstream-source"
  local origin revision
  [ ! -L "${dest}" ] && [ ! -e "${dest}/.git" ] && [ ! -L "${dest}/.git" ] &&
    [ -f "${marker}" ] && [ ! -L "${marker}" ] || return 1
  { IFS= read -r origin && IFS= read -r revision; } < "${marker}" || return 1
  [[ "${origin}" == "${url}" && "${revision}" =~ ^([a-f0-9]{40}|[a-f0-9]{64})$ ]]
}

migrate_checkout() (
  local dest="$1"
  local url="$2"
  local lock="${dest}/.snapshot-migration"
  mkdir "${lock}" || exit 1
  trap 'rmdir -- "${lock}"' EXIT

  if is_snapshot "${dest}" "${url}"; then
    exit 0
  fi
  python3 "${SCRIPT_DIR}/export_snapshot.py" "${dest}" "${url}" --backup "${BACKUP_DIR}"
)

clone_repo() {
  local category="$1"
  local name="$2"
  local url="$3"
  local allow_lfs="${4:-0}"
  local dest="${TP_DIR}/${category}/${name}"

  if is_snapshot "${dest}" "${url}"; then
    echo "[SKIP] ${category}/${name} (snapshot exists)"
    SKIPPED+=("${category}/${name}")
    return 0
  fi

  if [ ! -L "${dest}" ] && [ -e "${dest}/.git" ]; then
    if migrate_checkout "${dest}" "${url}"; then
      MIGRATED+=("${category}/${name}")
    else
      FAILED+=("${category}/${name} (${dest})")
    fi
    return 0
  fi

  if [ -e "${dest}" ] || [ -L "${dest}" ]; then
    echo "[FAIL] ${category}/${name}: destination exists without a recognized checkout or snapshot"
    FAILED+=("${category}/${name} (${dest})")
    return 0
  fi

  echo "[CLONE] ${category}/${name} <- ${url}"
  if clone_into_place "${url}" "${dest}" "${allow_lfs}"; then
    CLONED+=("${category}/${name}")
  else
    echo "[FAIL] ${category}/${name}"
    FAILED+=("${category}/${name} (${url})")
  fi
}

# retargeting (leju-gmr is Priority #1; keep LFS/assets intact if possible)
clone_repo "retargeting" "leju-gmr" "https://gitee.com/leju-robot/leju-gmr.git" 1
clone_repo "retargeting" "GMR"      "https://github.com/YanjieZe/GMR.git" 0
clone_repo "retargeting" "pyroki"   "https://github.com/chungmin99/pyroki.git" 0
clone_repo "retargeting" "mink"     "https://github.com/kevinzakka/mink.git" 0
clone_repo "retargeting" "UMR"      "https://github.com/hanyang9/UMR.git" 0
clone_repo "retargeting" "CoRe"     "https://github.com/tmjeong1103/CoRe.git" 0

# vision
clone_repo "vision" "SAM3DBody-cpp" "https://github.com/AmmarkoV/SAM3DBody-cpp.git" 0
clone_repo "vision" "toyxyz_RGBMocap" "https://github.com/toyxyz/toyxyz_RGBMocap.git" 0
clone_repo "vision" "GVHMR"   "https://github.com/zju3dv/GVHMR.git" 0
clone_repo "vision" "WHAM"    "https://github.com/yohanshin/WHAM.git" 0
clone_repo "vision" "ViTPose" "https://github.com/ViTAE-Transformer/ViTPose.git" 0
clone_repo "vision" "mmpose"  "https://github.com/open-mmlab/mmpose.git" 0
clone_repo "vision" "smplx"   "https://github.com/vchoutas/smplx.git" 0

# dynamics_and_opt
clone_repo "dynamics_and_opt" "pinocchio" "https://github.com/stack-of-tasks/pinocchio.git" 0
clone_repo "dynamics_and_opt" "crocoddyl" "https://github.com/loco-3d/crocoddyl.git" 0
clone_repo "dynamics_and_opt" "tsid"      "https://github.com/stack-of-tasks/tsid.git" 0

# control_and_rl
clone_repo "control_and_rl" "supermimic"          "https://github.com/HybridRobotics/supermimic.git" 0
clone_repo "control_and_rl" "mjlab_research"     "https://github.com/HybridRobotics/mjlab_research.git" 0
clone_repo "control_and_rl" "expressive-humanoid" "https://github.com/chengxuxin/expressive-humanoid.git" 0
clone_repo "control_and_rl" "ASAP"                "https://github.com/LeCAR-Lab/ASAP.git" 0
clone_repo "control_and_rl" "TWIST"               "https://github.com/YanjieZe/TWIST.git" 0
clone_repo "control_and_rl" "PBHC"                "https://github.com/TeleHuman/PBHC.git" 0
clone_repo "control_and_rl" "HOVER"               "https://github.com/NVlabs/HOVER.git" 0

echo ""
echo "=== Source Snapshot Summary ==="
echo "Downloaded: ${#CLONED[@]}"
echo "Migrated  : ${#MIGRATED[@]}"
echo "Skipped   : ${#SKIPPED[@]}"
echo "Failed    : ${#FAILED[@]}"

if [ "${#CLONED[@]}" -gt 0 ]; then
  printf '  [OK]   %s\n' "${CLONED[@]}"
fi
if [ "${#MIGRATED[@]}" -gt 0 ]; then
  printf '  [MIGRATED] %s\n' "${MIGRATED[@]}"
fi
if [ "${#SKIPPED[@]}" -gt 0 ]; then
  printf '  [SKIP] %s\n' "${SKIPPED[@]}"
fi
if [ "${#FAILED[@]}" -gt 0 ]; then
  printf '  [FAIL] %s\n' "${FAILED[@]}"
  exit 1
fi
exit 0
