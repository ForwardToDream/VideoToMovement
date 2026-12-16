#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TP_DIR="${ROOT_DIR}/reference/third_party"
ROBOTS_DIR="${ROOT_DIR}/reference/robots"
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
  local branch="${4:-}"
  local category_dir="${dest%/*}"
  local staging_dir staged_repo attempt
  local branch_args=()
  if [ -n "${branch}" ]; then
    branch_args=(-b "${branch}")
  fi

  mkdir -p "${category_dir}" || exit 1
  staging_dir="$(mktemp -d "${category_dir}/.${dest##*/}.XXXXXX")" || exit 1
  trap 'rm -rf -- "${staging_dir}"' EXIT
  staged_repo="${staging_dir}/${dest##*/}"

  for attempt in 1 2; do
    rm -rf -- "${staged_repo}"
    if [ "${allow_lfs}" = "1" ]; then
      if git clone --depth 1 "${branch_args[@]}" "${url}" "${staged_repo}"; then
        break
      fi
      rm -rf -- "${staged_repo}"
      echo "[RETRY] ${dest##*/} with GIT_LFS_SKIP_SMUDGE=1"
      if GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 "${branch_args[@]}" "${url}" "${staged_repo}"; then
        break
      fi
    else
      if GIT_LFS_SKIP_SMUDGE=1 git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=60 clone --depth 1 "${branch_args[@]}" "${url}" "${staged_repo}"; then
        break
      fi
    fi
    if [ "${attempt}" -eq 2 ]; then
      exit 1
    fi
    echo "[RETRY] ${dest##*/} (attempt 2/2)"
    sleep 2
  done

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

MAX_JOBS="${CLONE_MAX_JOBS:-4}"
if ! [[ "${MAX_JOBS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "CLONE_MAX_JOBS must be a positive integer" >&2
  exit 1
fi

STATUS_DIR="$(mktemp -d "${TMPDIR:-/tmp}/clone_repos_status.XXXXXX")" || exit 1
trap 'rm -rf -- "${STATUS_DIR}"' EXIT
JOBS=()

run_repo_job() {
  local dest="$1" url="$2" allow_lfs="$3" status_file="$4" branch="${5:-}"
  local result=FAIL

  if [ ! -L "${dest}" ] && [ -e "${dest}/.git" ]; then
    if migrate_checkout "${dest}" "${url}"; then
      result=MIGRATED
    fi
  elif [ -e "${dest}" ] || [ -L "${dest}" ]; then
    echo "[FAIL] ${dest}: destination exists without a recognized checkout or snapshot"
  else
    echo "[CLONE] ${dest##*/} <- ${url}${branch:+ (${branch})}"
    if clone_into_place "${url}" "${dest}" "${allow_lfs}" "${branch}"; then
      result=CLONED
    fi
  fi
  printf '%s\n' "${result}" > "${status_file}"
}

clone_repo() {
  local root_base="$1" path="$2/$3" url="$4" allow_lfs="$5" branch="${6:-}"
  local dest="${root_base}/${path}"
  local label="${root_base##*/}/${path}"
  if is_snapshot "${dest}" "${url}"; then
    SKIPPED+=("${label}")
    return
  fi
  while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS}" ]; do
    wait -n 2>/dev/null || sleep 0.2
  done
  local idx="${#JOBS[@]}"
  JOBS+=("${label}")
  run_repo_job "${dest}" "${url}" "${allow_lfs}" "${STATUS_DIR}/${idx}" "${branch}" &
}

collect_jobs() {
  wait
  local idx result
  for idx in "${!JOBS[@]}"; do
    IFS= read -r result < "${STATUS_DIR}/${idx}" || result=FAIL
    case "${result}" in
      CLONED)   CLONED+=("${JOBS[idx]}") ;;
      MIGRATED) MIGRATED+=("${JOBS[idx]}") ;;
      *)        FAILED+=("${JOBS[idx]}") ;;
    esac
  done
}

repositories="$(python3 - "${SCRIPT_DIR}/../resources.json" <<'PYTHON'
import json
import re
import sys

with open(sys.argv[1], encoding="utf-8") as manifest:
    data = json.load(manifest)
sections = [
    ("third_party", data.get("repositories", {})),
    ("robots", data.get("robot_repositories", {})),
]
for root_kind, groups in sections:
    for category, entries in groups.items():
        names = set()
        for entry in entries:
            name, url = entry["name"], entry["url"]
            lfs = entry.get("lfs", False)
            branch = entry.get("branch", "")
            if name in names:
                sys.exit(f"Duplicate repository: {root_kind}/{category}/{name}")
            names.add(name)
            if not all(re.fullmatch(r"[\w-][\w.-]*", part) for part in (category, name)):
                sys.exit(f"Invalid repository destination: {root_kind}/{category}/{name}")
            if not re.fullmatch(r"https://\S+", url) or not isinstance(lfs, bool) or not isinstance(branch, str):
                sys.exit(f"Invalid repository settings: {root_kind}/{category}/{name}")
            print(root_kind, category, name, url, int(lfs), branch, sep="\t")
PYTHON
)" || exit 1

while IFS=$'\t' read -r root_kind category name url allow_lfs branch; do
  [ -n "${category}" ] || continue
  if [ "${root_kind}" = "robots" ]; then
    clone_repo "${ROBOTS_DIR}" "${category}" "${name}" "${url}" "${allow_lfs}" "${branch}"
  else
    clone_repo "${TP_DIR}" "${category}" "${name}" "${url}" "${allow_lfs}" "${branch}"
  fi
done <<< "${repositories}"

collect_jobs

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
